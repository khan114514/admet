# Maintenance Controller Summary

- training windows: `46`
- endpoints: `8`
- training accuracy: `0.6522`
- leave-one-endpoint-out accuracy: `0.2609`
- mean utility regret: `0.0162`

## Oracle Strategy Counts

- `chemotype_coverage_replay_30`: `18`
- `random_replay_30`: `11`
- `scaffold_replay_30`: `9`
- `full_retrain`: `5`
- `warm_start`: `2`
- `ensemble`: `1`

## Tree Rules

```text
|--- scaffold_novelty_rate <= 0.93
|   |--- tpsa_kl <= 0.58
|   |   |--- mw_kl <= 0.08
|   |   |   |--- class: scaffold_replay_30
|   |   |--- mw_kl >  0.08
|   |   |   |--- class: chemotype_coverage_replay_30
|   |--- tpsa_kl >  0.58
|   |   |--- class: random_replay_30
|--- scaffold_novelty_rate >  0.93
|   |--- tpsa_kl <= 0.23
|   |   |--- class: random_replay_30
|   |--- tpsa_kl >  0.23
|   |   |--- class: full_retrain
```