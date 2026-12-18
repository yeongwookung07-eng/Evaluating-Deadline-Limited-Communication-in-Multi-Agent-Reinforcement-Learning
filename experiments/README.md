# Communication Efficiency in Multi-Agent Reinforcement Learning

**Evaluating Deadline-Limited Communication in Multi-Agent Reinforcement Learning: Delivery, Computation, and Control**

**Completed · December 2026**  |  Python · PyTorch · NumPy · SciPy · Matplotlib · pytest

## 1. Project Overview

**Can a team send 80% fewer bytes and still take the same actions?** In one five-agent Hallway setting, it did across all 400 paired episodes. We measured how message delivery, sender selection, computation time, and the use of received information affected decisions and team rewards.

We analyzed [simulation logs](../results/runs/) from Hallway and Broadcast and used pairs of handwritten digits from MNIST for the MNIST-sum task.

## 2. Research and Implementation

The evaluation follows each message from the sender to the action the receiver executes. The two deadlines affect different stages.

```mermaid
flowchart LR
    A["Agent observations"] --> B["Sender selection<br/>CPU preparation"]
    B --> C["Network<br/>Offered bytes"]
    C --> D{"Arrives<br/>in time?"}
    D -->|Yes| E["Update cache"]
    D -->|No| F["Retain prior input"]
    E --> G["Receiver policy"]
    F --> G
    G --> H{"Action<br/>ready?"}
    H -->|Yes| I["Execute action"]
    H -->|No| J["Apply fallback"]
    I --> K["Team reward"]
    J --> K
```

The diagram shows the hard-deadline Broadcast evaluation. The MNIST-sum task has a single reception deadline and no cache.

### ① Validating the learned policies

- Compared policies trained independently with and without communication.
- Evaluated five-agent Hallway with oracle demonstrations and Broadcast without them.
- Checked whether policies learned the task before attributing performance differences to communication. Broadcast passed the learning check. XOR failed across all ten seeds.

### ② Comparing traffic with received information

- Modeled bandwidth limits and deadlines for receiving messages and taking actions.
- Measured bytes offered for transmission and payload bytes delivered on time.
- Tracked sender identities, message timestamps, cached information, and CPU preparation time.

### ③ Measuring the effect of sender selection

- Compared full transmission (Full), round robin (RR), uniform random selection, and a priority heuristic (DAC).
- Replayed a decision with the same policy, environment state, and message count while varying the senders.
- Resumed the original scheduling rule and compared subsequent actions and cumulative rewards.

### ④ Checking how policies use received information

- Trained a separate decoder (probe) to recover the hidden bit from the receiver’s input in Broadcast.
- Compared the probe’s accuracy with the original policy’s accuracy on held-out episodes.
- Trained the action output layer with additional labeled examples and evaluated the actions agents executed under a deadline.

## 3. Key Experimental Results

![Sender substitutions changed returns in 14–19% of sampled states. Receiver training improved accuracy, but the gain vanished at 500 μs of extra computation. The largest observed MNIST-sum gain occurred at 750 μs.](../docs/project_results.png)

| Analysis | Result |
| --- | --- |
| [Traffic reduction](../results/runs/review_identity_20261119_001/) | In Hallway’s Slow/5 ms setting, only one packet could arrive on time. With fixed preparation times and aligned transmission order, RR reduced offered bytes by **80%**. Received messages, cache histories, actions, and rewards matched across **400 paired episodes**. |
| [Sender selection](../results/tmlr_revision/results/editorial_audit.json) | Across four Hallway conditions covering 2,654 sampled states, changing senders while keeping the message count fixed changed subsequent returns in **13.94–18.86%** of states. |
| [Information use](../results/runs/tmlr_receiver_probe_20261119_001/summary.json) | When the Broadcast selector knew the source, the probe achieved **99.91–100%** accuracy and the acting policies achieved **64.17–78.44%**. |
| [Policy improvement](../results/tables/receiver_controls_acting_rows.csv) | With ordinary RR access and a 2 ms deadline, 100 supervised updates raised accuracy from 56.58% to 63.01%, a gain of **6.43 percentage points** [3.32, 9.54]. |
| [Computation time](../results/tables/hard_action.csv) | When agents repeated their previous action after missing the 2 ms deadline, the gain was **5.63 percentage points** [1.80, 9.46]. Adding 500 μs of processing made every candidate action late and eliminated the gain. |
| [Transmission timing](../results/tables/external_deadlines.csv) | At a modeled 750 μs cutoff and 8.5 offered bytes per episode, using known packet readiness improved MNIST-sum accuracy by **10.59 percentage points** [7.25, 13.92] over one random schedule. Averaging over all random schedules with the same packet count gave **9.88 points** on the original pairs and **9.86 points** [7.36, 12.37] on [1,024 new pairs](../docs/research_experiment_journal.md). |

Brackets show 95% confidence intervals for paired gains across training seeds. Broadcast used ten seeds and MNIST-sum used three.

## 4. Analysis and Conclusions

- **Lower traffic can preserve received information.** In the one-packet Hallway setting, RR removed transmissions that would have missed the deadline.
- **Equal message counts can hide different information.** When two packets could arrive, sender histories differed in all 400 Hallway pairs despite equal counts on shared steps.
- **Computation time can erase a performance gain.** A better decision helps only if the agent can execute it in time.
- **Policies can leave useful information unused.** The Broadcast probe recovered the hidden bit more reliably than the original policies acted on it. Additional supervision improved the actions agents executed.

The results do not establish that DAC consistently outperforms other selectors or that the findings generalize across large benchmarks. In Hallway, a controller using only local distance and a shared clock solved all 1,024 starts without messages. [Detailed findings and limitations](docs/RESULTS.md)

## 5. Project Outcome

We built an evaluation framework that tracks which messages arrive, what they cost to process, and how they affect the actions agents execute and the rewards they earn. The final CPU audit verified 6,175 original assets and loaded 375 checkpoints. All 66 tests passed.

**Quick start** — From the repository root, check the original data files with Python 3. This takes no model training or additional packages.

```bash
python experiments/prepare_inputs.py --check-only
```

For the full CPU evaluation, follow the [setup guide](../experiments/docs/REPRODUCE.md). The [experiment log](../docs/research_experiment_journal.md) covers the follow-up and its separate data files.

[Experiment map](docs/EXPERIMENTS.md) · [Configuration guide](docs/CONFIGURATION.md) · [Reproduction instructions](docs/REPRODUCE.md)

<details>
<summary>Analysis scripts and inputs</summary>

| Helper | Purpose |
| --- | --- |
| `plot_project_results.py` | Rebuild the four README plots from the saved Hallway analysis and three result CSVs. Run `python experiments/plot_project_results.py` from the repository root. |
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
