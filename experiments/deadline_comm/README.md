# Deadline-limited communication experiments

These experiments test what explains communication-efficiency comparisons under action deadlines and persistent receiver caches. They hold policy weights and reset seeds fixed where the question concerns delivery or selection, and distinguish those interventions from independently trained references.

Implementations cover Oracle-assisted Hallway, Oracle-free hidden-source broadcast/XOR, the MNIST-sum communication game, and SMACv2 feasibility checks. Manipulated variables include channel access, sender choice, cache history, preparation time and the acting receiver head. Measurements include offered bytes, delivered payload and identities, cache state, deadline misses, actions, returns and accuracy.

The [experiment map](../docs/EXPERIMENTS.md) lists each question, entry point, configuration and control. YAML files in [configs](configs) retain original seeds and budgets. [Results](../../results/README.md) and [checkpoints](../../checkpoints/README.md) contain completed observations, including failed learning and replay checks. [Research scope](../docs/RESEARCH.md) and [findings](../docs/RESULTS.md) explain the supported interpretation.

Run `python experiments/prepare_inputs.py` from the repository root before using saved inputs. Shared recurrent-agent, replay and TD components are in `models/shared/`; QMIX is in `models/qmix/`. [Tests](../../tests/README.md) cover implementation contracts. See [setup](../docs/REPRODUCE.md) for verification and external dependencies.

## MNIST-sum follow-up · 2026-12-18

**Completed.** On 1,024 new image pairs, choosing packets that could arrive by 750 μs improved expected accuracy from 19.54% to 29.40% at equal traffic. The gain was **9.86 percentage points** [7.36, 12.37] across three frozen policies. This check averages over all random schedules with the same packet count. The original 10.59-point result used one schedule on different pairs.

[Analysis and rerun command](../../docs/research_experiment_journal.md) · [Code](../../experiments/deadline_comm/mnist_disjoint_panel.py) · [Settings](../../experiments/deadline_comm/configs/mnist_disjoint_panel.yaml) · [Results](../../results/followup/mnist_disjoint_20261218_001/results.json)
