# Evaluating Deadline-Limited Communication in Multi-Agent Reinforcement Learning: Delivery, Computation, and Control

Five agents send messages, but only the first packet arrives before the team must act. Would the team behave differently if the other four agents stayed silent?

In one Hallway experiment, round robin cut offered traffic by **80%** while preserving every received update, action, and reward across **400 paired episodes**. This personal project examines when traffic savings change what agents know, how much time they have to act, and which actions they execute.

The main analyses used [simulation logs](results/runs/) from Hallway and Broadcast and pairs of handwritten digit images from the MNIST dataset for the MNIST-sum task.

[Experiments and configurations](experiments/docs/EXPERIMENTS.md) · [Models](models/) · [Checkpoints](checkpoints/) · [Result tables](results/tables/) · [Setup](experiments/docs/REPRODUCE.md)

## Evaluation protocol

1. **Validate the learned policies.** We compared policies trained independently under different communication conditions. Five-agent Hallway used oracle demonstrations. Broadcast used no oracle and passed its learning criterion. XOR failed in all ten seeds.
2. **Track what arrives on time.** We compared full transmission (Full) with round robin (RR) using the same checkpoints, initial states, and cache rules. We recorded offered bytes, delivered payloads, sender identities, timestamps, and cached messages. Separate runs used fixed preparation times and measured CPU times.
3. **Isolate sender choice.** We copied the environment and controller state, changed the senders for one decision while keeping the delivered message count fixed, then resumed the original scheduling rule. We compared the remaining return under RR and the DAC priority heuristic with the average over all feasible sender combinations of the same size.
4. **Test how receivers use information.** We compared a separate decoder (a probe) with the acting policy on the same receiver inputs. We then trained the policy’s action head with additional labeled examples and evaluated the actions it executed in fresh episodes.

## Results

| Experiment | Finding | Evidence |
| --- | --- | --- |
| Hallway delivery | In Slow/5 ms, fixed readiness and aligned transmission order let RR reduce offered bytes by 80%. Delivery histories, caches, actions, and rewards matched across 10 seeds × 20 resets × 2 cache settings. | [Paired traces](results/runs/review_identity_20261119_001/) |
| Hallway sender choice | Across 2,654 sampled states, the fraction where changing senders changed subsequent return ranged from 13.94% to 18.86% across four conditions. When episodes had equal weight, all four intervals for the original choice’s advantage over uniform selection included zero. | [Sender analysis](results/tmlr_revision/results/editorial_audit.json) |
| Broadcast decoding | When the selector knew which agent held the source information, probe accuracy reached 99.91–100%. The original acting policies achieved 64.17–78.44%. | [Probe results](results/runs/tmlr_receiver_probe_20261119_001/summary.json) |
| Broadcast receiver training | With ordinary RR access and a 2 ms deadline, 100 supervised updates to the action head raised accuracy from 56.58% to 63.01%. The paired gain was **6.43 pp** [3.32, 9.54]. | [Receiver CSV](results/tables/receiver_controls_acting_rows.csv) |
| Broadcast computation | When agents repeated their previous action after missing the 2 ms deadline, the gain was **5.63 pp** [1.80, 9.46]. Adding 500 μs of processing made every candidate action late and eliminated the gain. | [Deadline CSV](results/tables/hard_action.csv) |
| MNIST-sum transmission | At a modeled 750 μs cutoff, both rules offered 8.5 bytes per episode on average. With known packet readiness, expected accuracy reached 29.37% versus 18.78% for random admission, a gain of **10.59 pp** [7.25, 13.92]. | [Admission CSV](results/tables/external_deadlines.csv) |

Gains are in percentage points (pp). Brackets show 95% confidence intervals for paired differences across independent training seeds. Broadcast used ten seeds and MNIST-sum used three. We averaged repeated CPU measurements within each seed.

## Interpretation and limits

- **Equal message counts can hide different information.** When two packets could arrive in Medium/2 ms, Full and RR delivered equal counts on shared steps, yet sender histories differed in all 400 pairs.
- **Sender choice can matter without a clear winner.** Giving equal weight to states or to episodes changed the estimated advantage. The results do not establish a consistent advantage for DAC.
- **Timing affects whether better decisions reach the environment.** The adapted receiver needed time to execute its action. In MNIST-sum, random admission also pulled ahead when [readiness estimates became noisy and costly](results/tables/uncertain_readiness.csv).

A controller using only local distance and a shared clock achieved a return of 20 without messages on all 1,024 Hallway starts. The learned policies’ gains therefore do not establish that Hallway requires communication.

The [experiment record](experiments/docs/RESULTS.md) covers the failed early SMACv2 learning check, the later independent replay failure, and the limited technical smoke test. [Separate sequential experiments](experiments/docs/SEQUENTIAL_SENDER_REPLAY.md) tested specific policies and decisions. Generalization across standard benchmarks remains open.

## Reproduce the recorded results

Follow the [setup guide](experiments/docs/REPRODUCE.md), then run these commands from the repository root. They verify the saved inputs and recompute results on CPU without training new policies.

```bash
python experiments/verify_results.py --recompute --tests
python experiments/reproduce_paper_tables.py
```

Compare the output in `results/local_recompute/paper_tables/` with the [included CSV files](results/tables/). The [verification guide](experiments/docs/TABLE_REPRODUCTION.md) describes which comparisons the scripts reproduce. The [input manifest](results/manifest.json) lists the saved files and their checksums.

## MNIST-sum follow-up · 2026-12-18

**Completed.** On 1,024 new image pairs, choosing packets that could arrive by 750 μs improved expected accuracy from 19.54% to 29.40% at equal traffic. The gain was **9.86 percentage points** [7.36, 12.37] across three frozen policies. This check averages over all random schedules with the same packet count. The original 10.59-point result used one schedule on different pairs.

[Analysis and rerun command](docs/research_experiment_journal.md) · [Code](experiments/deadline_comm/mnist_disjoint_panel.py) · [Settings](experiments/deadline_comm/configs/mnist_disjoint_panel.yaml) · [Results](results/followup/mnist_disjoint_20261218_001/results.json)
