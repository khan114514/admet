# ChEMBL 36 Endpoint Suite Overview

| strategy | endpoints | mean_fp_roc_auc | mean_bp_roc_auc | mean_ood_roc_auc | mean_time_relative_to_full_retrain | mean_storage_relative_to_full_retrain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full_retrain | 8 | 0.8447 | 0.9004 | 0.5664 | 1.0000 | 1.0000 |
| ensemble | 8 | 0.7883 | 0.8787 | 0.5494 | 0.3112 | 6.7499 |
| random_replay_30 | 8 | 0.7479 | 0.8994 | 0.5218 | 0.1293 | 1.0000 |
| chemotype_coverage_replay_30 | 8 | 0.7478 | 0.8955 | 0.5217 | 0.1953 | 1.0000 |
| scaffold_replay_30 | 8 | 0.7435 | 0.8986 | 0.5274 | 0.1329 | 1.0000 |
| warm_start | 8 | 0.7254 | 0.8988 | 0.5210 | 0.1273 | 1.0000 |