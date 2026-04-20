# ChEMBL 36 Endpoint Suite Overview

| strategy | endpoints | mean_fp_roc_auc | mean_bp_roc_auc | mean_ood_roc_auc | mean_time_relative_to_full_retrain | mean_storage_relative_to_full_retrain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full_retrain | 8 | 0.8376 | 0.8926 | 0.5551 | 1.0000 | 1.0000 |
| ensemble | 8 | 0.7879 | 0.8727 | 0.5596 | 0.2904 | 6.7496 |
| chemotype_coverage_replay_30 | 8 | 0.7411 | 0.8895 | 0.5147 | 0.1485 | 0.9999 |
| scaffold_replay_30 | 8 | 0.7325 | 0.8928 | 0.5156 | 0.1419 | 1.0000 |
| random_replay_30 | 8 | 0.7238 | 0.8927 | 0.5120 | 0.1325 | 1.0001 |
| warm_start | 8 | 0.7208 | 0.8907 | 0.5053 | 0.1194 | 1.0000 |