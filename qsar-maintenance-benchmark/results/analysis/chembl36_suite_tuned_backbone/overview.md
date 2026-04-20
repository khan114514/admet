# ChEMBL 36 Endpoint Suite Overview

| strategy | endpoints | mean_fp_roc_auc | mean_bp_roc_auc | mean_ood_roc_auc | mean_time_relative_to_full_retrain | mean_storage_relative_to_full_retrain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full_retrain | 8 | 0.8399 | 0.8954 | 0.5558 | 1.0000 | 1.0000 |
| ensemble | 8 | 0.7870 | 0.8749 | 0.5463 | 0.3016 | 6.7497 |
| chemotype_coverage_replay_30 | 8 | 0.7332 | 0.8942 | 0.5210 | 0.1356 | 0.9999 |
| scaffold_replay_30 | 8 | 0.7246 | 0.8952 | 0.5164 | 0.1415 | 0.9999 |
| random_replay_30 | 8 | 0.7242 | 0.8951 | 0.5106 | 0.1228 | 1.0000 |
| warm_start | 8 | 0.7138 | 0.8951 | 0.5142 | 0.1178 | 0.9999 |