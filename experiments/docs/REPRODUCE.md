# Setup and execution

## Install and prepare

The verified clean installation uses Linux x86-64, Python 3.13.12 and CPU-only PyTorch 2.15.0. It starts from a fresh GitHub source download with no inherited Python packages. The original research environment (PyTorch 2.11.0+cu128, NumPy 2.4.4) is a separate provenance record; it is not required for the saved-result audit.

Run from the root of a fresh clone or extracted GitHub source ZIP:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experiments/requirements.txt -c experiments/constraints-cpu-verified.txt
python experiments/verify_results.py --recompute --tests
python experiments/reproduce_paper_tables.py
```

The constraints file records the package versions actually tested. Other Python/platform combinations are not certified. The main verification command prepares its inputs automatically. The table command then writes `results/local_recompute/paper_tables/{external_deadlines,receiver_controls_acting_rows,uncertain_readiness,hard_action}.csv` and `verification.json`, checks reference values and exits nonzero on a difference. [Table mapping and scope](TABLE_REPRODUCTION.md) distinguish reaggregation, model inference and a new experiment.

The repository includes 375 checkpoints and 106 generated NumPy archives, together with summaries and traces. [The manifest](../../results/manifest.json) lists 6,175 scientific assets with original paths, sizes and SHA-256. Preparation verifies every entry and creates independent working copies at original paths, refusing to overwrite different files. Allow about 0.8 GB for the extra working copies, in addition to the download and Python environment. For a hash-only check: `python experiments/prepare_inputs.py --check-only`.

Original YAML configurations are in [the configuration catalogue](CONFIGURATION.md). They preserve seeds, budgets, checkpoint paths and controls. No GPU, raw MNIST download, StarCraft II installation or training is required for the default commands above.

## Verify the recorded analysis

```bash
python experiments/verify_results.py --recompute --tests
```

This verifies input hashes, loads all checkpoint files on CPU, recomputes sender/history statistics and receiver probes, checks receiver intervention logs, compares saved MNIST-sum probabilities and runs a small frozen-policy replay. It also runs the tests in `tests/`. Regenerated comparisons use temporary directories. No training campaign is launched.

Individual checks:

```bash
python experiments/inspect_checkpoints.py
python experiments/verify_statistics.py
python experiments/verify_models.py --probes --smoke
python -m pytest -q -p no:cacheprovider tests
```

Run preparation before the statistics and model checks. `inspect_checkpoints.py` checks tensor deserialization for every checkpoint; the other checks load the relevant policy architectures and recompute the stated comparisons. Loading a checkpoint is not itself a new evaluation of its performance.

## MNIST inputs and full external-game inference

Raw MNIST images are obtained separately. The downloader validates the four expected gzip checksums:

```bash
python experiments/fetch_mnist.py
python experiments/verify_results.py --external-data experiments/deadline_comm/external_biases/data
```

See `python experiments/fetch_mnist.py --help` for a custom destination. The inference command uses saved models and original test inputs to regenerate external-game results without training. Default verification already checks saved probabilities and labels included in `results/data/`.

The six common 1,500-update continuation states and six selected 12,000-update states are included. `experiments/reproduce_external_continuation.py` prints continuation commands by default; its `--execute` option starts training and is unnecessary for verification.

## Other experiments

See [the experiment map](EXPERIMENTS.md) for entry points and controls. Copy a YAML and select a new output directory before a new experiment; preparation populates original paths with completed observations. CPU timings depend on hardware and process conditions.

SMACv2 requires a separate StarCraft II installation, maps and simulator dependencies. Files include the earlier failed learning checks, later learning milestone and failed independent replay, and technical-smoke observations. CPU verification does not establish a successful SMACv2 deployment comparison.

## Verification scope

The CPU checks covered 6,175 asset hashes, 375 checkpoints, 2,654 sampled states, 800 paired prefixes, 100 receiver probe conditions, and 1,200 receiver intervention episodes. The original suite passed 63 tests and skipped one missing fixture. The [follow-up](../../docs/research_experiment_journal.md) includes the fixture and two additional tests. All 66 passed. See the [verification logs](validation_clean_cpu_20261126.json).

The timing analysis uses saved observations from 18,000 broadcast episodes. For new measurements, copy the YAML configurations and choose fresh output directories. Host load can affect timing. New MNIST evaluations require the raw images. See the [deployment guide](../deadline_comm/deployment_robustness/README.md) for commands and limitations.
