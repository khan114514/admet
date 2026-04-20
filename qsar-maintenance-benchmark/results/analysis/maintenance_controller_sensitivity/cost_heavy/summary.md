# Maintenance Controller Summary

- training windows: `46`
- endpoints: `8`
- training accuracy: `0.6087`
- leave-one-endpoint-out accuracy: `0.1739`
- mean utility regret: `0.0240`

## Oracle Strategy Counts

- `scaffold_replay_30`: `14`
- `random_replay_30`: `12`
- `chemotype_coverage_replay_30`: `9`
- `warm_start`: `9`
- `ensemble`: `1`
- `full_retrain`: `1`

## Tree Rules

```text
|--- logp_kl <= 0.08
|   |--- nn_tanimoto_distance_mean <= 0.59
|   |   |--- class: scaffold_replay_30
|   |--- nn_tanimoto_distance_mean >  0.59
|   |   |--- class: scaffold_replay_30
|--- logp_kl >  0.08
|   |--- nn_tanimoto_distance_mean <= 0.63
|   |   |--- nn_tanimoto_distance_mean <= 0.60
|   |   |   |--- class: chemotype_coverage_replay_30
|   |   |--- nn_tanimoto_distance_mean >  0.60
|   |   |   |--- class: random_replay_30
|   |--- nn_tanimoto_distance_mean >  0.63
|   |   |--- logp_kl <= 0.25
|   |   |   |--- class: random_replay_30
|   |   |--- logp_kl >  0.25
|   |   |   |--- class: warm_start
```