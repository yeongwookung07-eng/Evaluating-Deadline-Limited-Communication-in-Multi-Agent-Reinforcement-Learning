# Experiment log

## MNIST-sum image panel check · 2026-12-18

**Registered before evaluation.** Test whether a favorable image panel or random schedule explains the 750 μs gain. Use three fixed policies, 1,024 new pairs, exact equal-count random admission, and separate no-bias controls. One CPU thread, 120 seconds. [Protocol](../experiments/deadline_comm/configs/mnist_disjoint_panel.yaml)

`python -m experiments.deadline_comm.mnist_disjoint_panel --config experiments/deadline_comm/configs/mnist_disjoint_panel.yaml --data ../experiments/deadline_comm/external_biases/data` → `results/followup/mnist_disjoint_20261218_001/`.

Require positive gains for each seed and a positive 95% paired t lower bound. Verify both deadline extremes and Full delivery identity. See the YAML for the exact estimand and sampling exclusions.

## Outcome and interpretation

**Completed.** We excluded 4,597 distinct test image IDs used as speaker or listener inputs in the two earlier primary panels. We drew 2,048 different images from the remaining pool without replacement. The three training seeds shared these 1,024 pairs and the same balanced, shuffled readiness times. The exclusion does not cover auxiliary shuffle draws.

| Comparison at 750 μs | Informed | Random | Gain in percentage points |
| --- | ---: | ---: | ---: |
| Original pairs, one sampled schedule | 29.37% | 18.78% | 10.59 [7.25, 13.92] |
| Original pairs, exact schedule average | 29.37% | 19.49% | 9.88 [7.16, 12.60] |
| New pairs, exact schedule average | 29.40% | 19.54% | 9.86 [7.36, 12.37] |
| New pairs, independently trained no-bias controls | 9.179% | 9.162% | 0.016 [0.007, 0.026] |

With 17 bytes per offer, both rules spend 8.5 bytes per episode on average. Informed admission delivers one payload byte on 50% of episodes. Random admission delivers it on 25% in expectation. A uniform schedule with exactly 512 offers includes any given pair with probability 512/1,024. We used that probability to average over schedules, including the cost of late offers. We integrated the learned distributions over 20 messages and 19 actions.

Seed gains were 9.70, 8.95 and 10.95 points. The paired 95% Student t interval uses three training seeds, conditional on the shared image panel. The result passed the registered criterion. At 250 μs no packet arrived and at 1,250 μs every packet arrived. Both extremes gave zero advantage. Full transmission and informed admission produced identical received action distributions at all five deadlines. The no-bias policies separately learned little useful communication, so their small gain is descriptive.

The timing benefit persisted with new images and exact averaging. Readiness was known at no extra cost. This one-step model does not establish a hardware speedup or a general scheduling advantage. A remaining question is whether a measured readiness predictor could retain the benefit after its own inference time. The existing [error and cost study](../results/tables/uncertain_readiness.csv) documents a reversal at high cost and noise.

[Original comparison](../results/tables/external_deadlines.csv) · [New per-seed values and input hashes](../results/followup/mnist_disjoint_20261218_001/results.json) · [Predictions and image IDs](../results/followup/mnist_disjoint_20261218_001/predictions.npz)

## Reproduction and audit

The new CPU evaluation took 5.94 seconds inside the evaluator, including loading and inference on six existing checkpoints. No training or GPU was used. The 750 μs deadline is a simulated reception cutoff. After [environment setup](../experiments/docs/REPRODUCE.md), run from the project root with a fresh output path.

```bash
python experiments/prepare_inputs.py
python experiments/fetch_mnist.py
python -m experiments.deadline_comm.mnist_disjoint_panel --config experiments/deadline_comm/configs/mnist_disjoint_panel.yaml --output results/local_recompute/disjoint_001
```

The original CPU audit verified 6,175 asset hashes, loaded 375 checkpoints, checked 2,400 paired episodes and 2,654 sampled sender states, and recomputed 100 probe conditions. The receiver checks cover 1,200 adaptation episodes and 18,000 fallback episodes. The four exported tables agreed with their reference values. Running the original MNIST inference again from checksum-verified images reproduced the saved predictions. The review covered the six headline results and their evaluation code. Historical training and full simulator campaigns were not repeated.

The original test run passed 63 tests and skipped one missing fixture. We recovered that fixture, added checks for the random schedule calculation and all 30 new seed/condition rows, and tightened the receiver audit to reject duplicate or missing episodes and mismatched resets. The revised suite passed all 66 tests. The stricter receiver audit passed on all recorded episodes.

## Project completed · 2026-12-18

The four [overview plots](project_results.png) use the recorded Hallway sender analysis, Broadcast receiver and fallback tables, and original MNIST-sum deadline table. The curves connect tested settings. They do not estimate performance between settings. The [plot script](../experiments/plot_project_results.py) reads the saved values without running an experiment. The original data, controls, follow-up and known limits are retained for reproduction.
