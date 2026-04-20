# Maintenance Controller Summary

- training windows: `46`
- endpoints: `8`
- training accuracy: `0.5870`
- leave-one-endpoint-out accuracy: `0.0435`
- mean utility regret: `0.0310`

## Oracle Strategy Counts

- `scaffold_replay_30`: `13`
- `random_replay_30`: `11`
- `chemotype_coverage_replay_30`: `9`
- `warm_start`: `6`
- `full_retrain`: `4`
- `ensemble`: `3`

## Tree Rules

```text
|--- logp_kl <= 0.08
|   |--- nn_tanimoto_distance_mean <= 0.59
|   |   |--- class: scaffold_replay_30
|   |--- nn_tanimoto_distance_mean >  0.59
|   |   |--- class: chemotype_coverage_replay_30
|--- logp_kl >  0.08
|   |--- nn_tanimoto_distance_mean <= 0.63
|   |   |--- historical_train_rows <= 754.00
|   |   |   |--- class: random_replay_30
|   |   |--- historical_train_rows >  754.00
|   |   |   |--- class: chemotype_coverage_replay_30
|   |--- nn_tanimoto_distance_mean >  0.63
|   |   |--- historical_train_rows <= 1207.50
|   |   |   |--- class: warm_start
|   |   |--- historical_train_rows >  1207.50
|   |   |   |--- class: scaffold_replay_30
```