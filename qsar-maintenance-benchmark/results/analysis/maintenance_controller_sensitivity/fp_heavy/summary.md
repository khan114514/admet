# Maintenance Controller Summary

- training windows: `46`
- endpoints: `8`
- training accuracy: `0.5652`
- leave-one-endpoint-out accuracy: `0.3043`
- mean utility regret: `0.0303`

## Oracle Strategy Counts

- `chemotype_coverage_replay_30`: `13`
- `random_replay_30`: `11`
- `scaffold_replay_30`: `10`
- `full_retrain`: `8`
- `warm_start`: `3`
- `ensemble`: `1`

## Tree Rules

```text
|--- scaffold_novelty_rate <= 0.96
|   |--- logp_kl <= 0.08
|   |   |--- historical_train_rows <= 2908.00
|   |   |   |--- class: scaffold_replay_30
|   |   |--- historical_train_rows >  2908.00
|   |   |   |--- class: chemotype_coverage_replay_30
|   |--- logp_kl >  0.08
|   |   |--- current_train_rows <= 137.00
|   |   |   |--- class: chemotype_coverage_replay_30
|   |   |--- current_train_rows >  137.00
|   |   |   |--- class: random_replay_30
|--- scaffold_novelty_rate >  0.96
|   |--- class: full_retrain
```