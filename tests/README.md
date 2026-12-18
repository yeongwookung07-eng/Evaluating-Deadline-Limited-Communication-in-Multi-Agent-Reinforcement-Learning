# Implementation tests

Run from the repository root:

```bash
python -m pytest -q -p no:cacheprovider tests
```

Tests cover packet deadlines, cache updates, recurrent replay, batched learning, Oracle reference behavior, sender interventions, receiver resets, receiver heads, external-game objectives and SMACv2 protocol logic. CPU fixtures do not start a full training campaign or simulator.

Some checks inspect saved artifacts when present. Run `python experiments/prepare_inputs.py` to restore included results. The separate `experiments/verify_results.py --recompute` command checks recorded scientific comparisons. A unit-test pass alone does not reproduce an experiment's measured effect.

Deployment tests: `deployment_robustness/test_contracts.py` verifies exact readiness/no-cost limits, noise/cost boundaries, a cost-induced failure case, hard fallback selection, executed-action recurrent feedback and no-miss full-rollout identity. New saved-outcome audits are also run by `experiments/verify_results.py --recompute`.

The smoke test uses the bundled historical fixture in `fixtures/smoke_eval_003/` when the local run is absent. Workspace prefixes were removed from the copied paths. The test checks 10 episodes, 140 steps and 312 message records. The disjoint-panel tests enumerate all ten two-of-five schedules and independently check image exclusions and the saved gains.
