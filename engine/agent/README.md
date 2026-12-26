# antezero agent

The Python side of the engine that the labelling pipeline and learner use:

```
src/antezero_agent/
  env.py         BalatroEnv / BalatroVecEnv, start pools, action and observation layout (ids.json)
  models/        the policy network and the card-pick rules
tests/           python -m pytest tests, with engine/target/site on PYTHONPATH
```

Upstream's own trainer is not here: it picks at most five cards and cannot
play this engine's hand order. The learner is in `artifacts/imitate` and uses PyTorch Adam directly.
