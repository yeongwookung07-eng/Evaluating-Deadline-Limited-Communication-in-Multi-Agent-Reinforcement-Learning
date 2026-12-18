"""Independent checks on the random admission expectation and the saved follow-up."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.deadline_comm.mnist_disjoint_panel import compare


def test_equal_count_random_includes_late_offers():
    timely = np.array([True, False, True, False, False])
    full = np.array([[.9, .1], [.8, .2], [.2, .8], [.6, .4], [.4, .6]])
    missing = np.full_like(full, .5)
    target = np.array([0, 1, 0, 0, 1])
    scores = []
    for chosen in combinations(range(5), 2):
        scores.append(np.mean([full[i, y] if i in chosen and timely[i] else .5
                               for i, y in enumerate(target)]))
    row = compare(full, missing, target, timely, 17, timely)
    assert row['random_pct'] == pytest.approx(100 * np.mean(scores))


def test_saved_panel_and_deadline_scores():
    root = Path(__file__).resolve().parents[1] / 'results'
    out = root / 'followup/mnist_disjoint_20261218_001'
    result = json.loads((out / 'results.json').read_text())
    gen = torch.Generator().manual_seed(231124)
    old = set(torch.randint(10000, (2, 2048), generator=gen).flatten().tolist())
    for seed in range(3):
        with np.load(root / f'data/external_deadline/runs/mnist_deadline_20261123_002/seed{seed}_episodes.npz') as a:
            old.update(a['source_indices'])
            old.update(a['listener_indices'])
    with np.load(out / 'predictions.npz') as a:
        ids = a['ids']
        assert ids.shape == (2, 1024) and np.unique(ids).size == 2048
        assert not old.intersection(ids.flatten())
        assert len(result['rows']) == 30
        for row in result['rows']:
            full, zero = a[f"{row['arm']}_{row['seed']}"]
            idx = np.arange(1024), a['target']
            timely = a['ready_us'] + 220 <= row['deadline_us']
            delta = (full[idx] - zero[idx])[timely].sum() / 1024
            assert row['offers_each'] == timely.sum()
            assert row['gain_pp'] == pytest.approx(100 * delta * (~timely).mean())
