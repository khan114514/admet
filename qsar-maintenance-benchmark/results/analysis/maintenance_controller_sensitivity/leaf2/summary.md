# Maintenance Controller Summary

- training windows: `46`
- endpoints: `8`
- training accuracy: `0.5870`
- leave-one-endpoint-out accuracy: `0.1957`
- mean utility regret: `0.0259`

## Oracle Strategy Counts

- `scaffold_replay_30`: `12`
- `chemotype_coverage_replay_30`: `11`
- `random_replay_30`: `10`
- `warm_start`: `8`
- `full_retrain`: `4`
- `ensemble`: `1`

## Tree Rules

```text
|--- logp_kl <= 0.08
|   |--- scaffold_novelty_rate <= 0.86
|   |   |--- class: scaffold_replay_30
|   |--- scaffold_novelty_rate >  0.86
|   |   |--- class: chemotype_coverage_replay_30
|--- logp_kl >  0.08
|   |--- scaffold_novelty_rate <= 0.96
|   |   |--- nn_tanimoto_distance_mean <= 0.63
|   |   |   |--- class: chemotype_coverage_replay_30
|   |   |--- nn_tanimoto_distance_mean >  0.63
|   |   |   |--- class: warm_start
|   |--- scaffold_novelty_rate >  0.96
|   |   |--- class: full_retrain
```