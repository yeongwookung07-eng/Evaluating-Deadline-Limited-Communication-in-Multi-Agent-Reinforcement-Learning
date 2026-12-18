# Communication Efficiency in Multi-Agent Reinforcement Learning

## 1. Project overview

When agents send fewer messages and earn the same reward, what actually changed? We tracked each message from transmission to the action deadline to find out which updates arrived, how much time agents spent choosing senders, and whether the receiving agents used the information to make decisions.

The main analyses used [simulation logs](../results/runs/) from Hallway and Broadcast and pairs of handwritten digit images from MNIST for the MNIST-sum task.

## 2. How we evaluated communication

### Validate the learned policies

We compared policies trained independently with and without communication. We checked whether each policy learned the task before attributing poor performance to the communication method. Five-agent Hallway used oracle demonstrations. Broadcast learned without those demonstrations and passed the learning check. XOR failed in all ten training seeds.

### Compare attempted transmissions with timely delivery

We measured the bytes agents tried to send and the payloads that reached receivers before the deadline. Using the same policy checkpoints, initial states, and cache rules, we compared full transmission (Full) with round robin (RR). We recorded sender identities, arrival times, and cached messages to see whether agents received the same information.

### Isolate the effect of sender choice

We copied the environment and policy state at a decision point, then changed which agents sent messages while keeping the number of delivered messages fixed. After that decision, we resumed the original scheduling rule and measured how actions and cumulative rewards changed. We compared choices made by RR and the priority heuristic DAC with uniform random selection among feasible sender combinations.

### Test whether receivers use the information

We trained a separate decoder, called a probe, to recover the current hidden bit from the receiver’s input in Broadcast. We compared its accuracy with the original policy’s accuracy on held-out episodes. We then used additional labeled examples to train the policy’s action output layer and measured the actions agents actually executed in fresh episodes, including when computation ran past the deadline.

## 3. Key results

| Analysis | What we observed |
| --- | --- |
| [Traffic reduction](../results/runs/review_identity_20261119_001/) | In Hallway’s Slow/5 ms setting, only one packet could arrive in time. With fixed preparation times and aligned transmission order, RR cut attempted traffic by **80%**. Received messages, cached information, actions, and rewards matched across **400 paired episodes**. |
| [Sender choice](../results/tmlr_revision/results/editorial_audit.json) | We tested 2,654 Hallway states. Across four conditions, changing the senders changed subsequent cumulative reward in **13.94–18.86%** of sampled states. |
| [Information use](../results/runs/tmlr_receiver_probe_20261119_001/summary.json) | In Broadcast tests where the selector knew the information source, the probe reached **99.91–100%** accuracy. The acting policies reached **64.17–78.44%**. |
| [Receiver training](../results/tables/receiver_controls_acting_rows.csv) | With ordinary RR access and a 2 ms deadline, 100 supervised updates raised Broadcast accuracy from **56.58% to 63.01%**, a gain of **6.43 percentage points**. |
| [Computation time](../results/tables/hard_action.csv) | When agents repeated their previous action after missing the 2 ms deadline, the gain was **5.63 percentage points**. Adding 500 μs of processing made every candidate action late and eliminated the gain. |
| [Transmission timing](../results/tables/external_deadlines.csv) | In MNIST-sum, both methods offered 8.5 bytes per episode on average. At a modeled 750 μs cutoff, using known packet readiness raised expected accuracy from 18.78% with random admission to 29.37%, a gain of **10.59 percentage points**. |

### Follow-up on new MNIST images

The original 10.59-point gain used one random transmission schedule. Averaging all schedules with the same packet count gave 9.88 points on the original pairs. On 1,024 new pairs we measured **9.86 points** [7.36, 12.37]. All three policies benefited. The separately trained no-bias controls gained only 0.016 points. [Experiment design, results and checks](../docs/research_experiment_journal.md)

## 4. What the results mean

- **Sending fewer bytes can preserve what agents know.** In the one-packet Hallway setting, RR removed transmissions that would have missed the deadline anyway.
- **Equal message counts can hide different information.** When two packets could arrive, Full and RR delivered the same counts on shared steps, yet their sender histories differed in all 400 pairs.
- **A sender can affect reward without being consistently better.** When we weighted episodes equally, all four confidence intervals for the original selection’s advantage over uniform selection included zero. The results do not establish that DAC consistently outperforms other methods.
- **Useful information only improves control if the policy can act on it in time.** The probe showed what receivers could infer. The training and deadline tests showed how much of that information improved the actions they executed.

These findings depend on the tasks, trained policies, and timing conditions we tested. A controller using only local distance and a shared clock solved all 1,024 Hallway starts without communication. The [learning and replay limitations](docs/RESULTS.md) also restrict how far we can generalize to larger benchmarks.

## 5. Project outcome

We built an evaluation framework that traces how a communication decision affects traffic, delivery, computation time, and team reward. By replaying the same decision with different senders and checking the action each agent executed, we could identify where a communication change affected performance.

[Experiment map](docs/EXPERIMENTS.md) · [Configuration guide](docs/CONFIGURATION.md) · [Reproduction instructions](docs/REPRODUCE.md)

<details>
<summary>Analysis scripts and inputs</summary>

| Helper | Purpose |
| --- | --- |
| `prepare_inputs.py` | Verify file hashes and restore original input paths |
| `reproduce_paper_tables.py` | Recompute four CSV tables and compare them with reference extracts in results/table_sources; [coverage](docs/TABLE_REPRODUCTION.md) |
| `verify_results.py` | Recompute recorded analyses, optionally run tests and external inference |
| `verify_statistics.py` | Reaggregate sender, history and weighting comparisons |
| `verify_models.py` | Load policies, recompute probes and run a small frozen replay |
| `inspect_checkpoints.py` | Load all checkpoint tensors on CPU |
| `fetch_mnist.py` | Fetch and checksum the separate MNIST inputs |
| `reproduce_external_continuation.py` | Preview continuation commands; training requires `--execute` |

Start with [setup](docs/REPRODUCE.md). Inputs are packaged checkpoints, traces and YAML settings. Outputs are verification messages and temporary regenerated comparisons. [The findings](docs/RESULTS.md) describe scientific results and limits.

</details>
