"""Evaluate frozen MNIST-sum policies on image IDs excluded from two prior panels."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import t
import torch
import yaml

from .external_biases.mnist_sum_learning import Policy, image_batch, read_data
from .external_deadline.mnist_deadline_attribution import gate_status, reception_mask


def draw_panel(records, original, cfg):
    used = set()
    for row in records:
        test = row['test']
        gen = torch.Generator().manual_seed(test['seed'])
        # Recreate the main pair draw before the auxiliary shuffle diagnostic.
        used.update(torch.randint(10000, (2, test['pairs']), generator=gen).flatten().tolist())
    for seed in cfg['training_seeds']:
        with np.load(original / f'seed{seed}_episodes.npz') as saved:
            for key in ('source_indices', 'listener_indices'):
                used.update(saved[key].tolist())
    pool = np.setdiff1d(np.arange(10000), list(used))
    rng = np.random.default_rng(cfg['panel_seed'])
    ids = rng.choice(pool, (2, cfg['pairs']), replace=False)
    assert not used.intersection(ids.flatten()) and np.unique(ids).size == ids.size
    return ids, len(used), rng


@torch.inference_mode()
def predict(path, images, ids):
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert state['updates'] == 12000
    speaker, listener = Policy().eval(), Policy(True).eval()
    speaker.load_state_dict(state['speaker'])
    listener.load_state_dict(state['listener'])
    outputs = []
    # Evaluate all 20 symbols and the missing-message input in the same batch.
    symbols = torch.cat((torch.eye(20), torch.zeros(1, 20)))
    for i in range(0, ids.shape[1], 64):
        src, dst = ids[:, i:i+64]
        probs = speaker(image_batch(images, src)).softmax(-1).double()
        z = listener.cnn(image_batch(images, dst))
        inputs = torch.cat((z[:, None].expand(-1, 21, -1),
                            symbols.expand(len(dst), -1, -1)), -1)
        actions = listener.head(inputs).softmax(-1).double()
        full = torch.bmm(probs[:, None], actions[:, :20]).squeeze(1)
        outputs.append(torch.stack((full, actions[:, 20]), 1))
    result = torch.cat(outputs).numpy()
    np.testing.assert_allclose(result.sum(-1), 1, atol=1e-6)
    return result[:, 0], result[:, 1]


def compare(full, missing, target, timely, wire, offers):
    # Full offers everywhere. Informed offers only where arrival is possible.
    k = int(timely.sum())
    p = k / len(target)
    full_received = np.where(timely[:, None], full, missing)
    assert offers.sum() == k
    informed = np.where((timely & offers)[:, None], full, missing)
    np.testing.assert_array_equal(full_received, informed)
    # Uniform k-subsets give every pair inclusion probability k/n.
    random = p * full_received + (1 - p) * missing
    idx = np.arange(len(target)), target
    gain = 100 * (informed[idx] - random[idx]).mean()
    if k in (0, len(target)):
        assert gain == 0
    return dict(offers_each=k, offered_bytes_each=p * wire,
                informed_delivery=p, random_delivery=p*p,
                informed_pct=100 * informed[idx].mean(),
                random_pct=100 * random[idx].mean(), gain_pp=gain)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    cfg = yaml.safe_load(args.config.read_text())
    source = yaml.safe_load(Path(cfg['source_config']).read_text())
    torch.set_num_threads(cfg['threads'])
    torch.set_num_interop_threads(1)
    root = Path(source['checkpoint_run'])
    original = Path(source['output'])
    passed, gate = gate_status(root, cfg['training_seeds'])
    if not passed or gate['selected_updates'] != 12000:
        raise ValueError(gate)
    records = json.loads((root / 'summary.json').read_text())['records']
    ids, excluded, rng = draw_panel(records, original, cfg)
    dataset, hashes = read_data(args.data or Path(source['data']))
    reference = json.loads((original / 'input_hashes.json').read_text())
    assert hashes == reference['data']
    images, labels = dataset['test']
    target = labels.numpy()[ids].sum(axis=0)
    ready = rng.permutation(np.resize(source['readiness_us'], cfg['pairs']))
    out = args.output or Path(cfg['output'])
    out.mkdir(parents=True, exist_ok=False)
    arrays = dict(ids=ids, ready_us=ready, target=target)
    rows, models = [], {}
    for row in records:
        seed, arm = row['seed'], row['arm']
        path = Path(row['checkpoint'])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if arm == 'both':
            assert digest == reference['checkpoints'][str(path)]
        models[str(path)] = digest
        full, missing = predict(path, images, ids)
        arrays[f'{arm}_{seed}'] = np.stack((full, missing))
        for deadline in source['deadlines_us']:
            mask = reception_mask(ready, deadline, source['wire_bytes'],
                                  source['bandwidth_bytes_s'], source['propagation_us'])
            # Independently compute the sender's remaining transmission budget.
            available = deadline - ready - source['propagation_us']
            offers = available * source['bandwidth_bytes_s'] >= source['wire_bytes'] * 1e6
            result = compare(full, missing, target, mask, source['wire_bytes'], offers)
            rows.append(dict(arm=arm, seed=seed, deadline_us=deadline, **result))
        if time.monotonic() - start > cfg['wall_seconds']:
            raise TimeoutError('CPU evaluation budget exceeded')
    summary = {}
    for arm in ('both', 'no_bias'):
        group = sorted((r for r in rows if r['arm'] == arm and
                        r['deadline_us'] == cfg['primary_us']), key=lambda r: r['seed'])
        assert [r['seed'] for r in group] == cfg['training_seeds']
        gains = np.array([r['gain_pp'] for r in group])
        half = t.ppf(.975, len(group)-1) * gains.std(ddof=1) / np.sqrt(len(group))
        summary[arm] = {k: np.mean([r[k] for r in group])
                        for k in ('informed_pct', 'random_pct', 'gain_pp')}
        summary[arm].update(seed_gains_pp=gains.tolist(),
                            ci95_pp=[gains.mean()-half, gains.mean()+half])
    primary = summary['both']
    supported = min(primary['seed_gains_pp']) > 0 and primary['ci95_pp'][0] > 0
    np.savez_compressed(out / 'predictions.npz', **arrays)
    result = dict(settings=cfg, excluded_images=excluded, primary=summary,
                  criterion_met=bool(supported), rows=rows, data_sha256=hashes,
                  checkpoint_sha256=models, seconds=time.monotonic()-start)
    (out / 'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(summary)


if __name__ == '__main__':
    main()
