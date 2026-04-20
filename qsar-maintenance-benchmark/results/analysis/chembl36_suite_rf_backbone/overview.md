# ChEMBL 36 Endpoint Suite Overview

| strategy | endpoints | mean_fp_roc_auc | mean_bp_roc_auc | mean_ood_roc_auc | mean_time_relative_to_full_retrain | mean_storage_relative_to_full_retrain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chemotype_coverage_replay_30 | 8 | 0.9078 | 0.8140 | 0.6375 | 1.1869 | 0.5025 |
| full_retrain | 8 | 0.8971 | 0.9270 | 0.6642 | 1.0000 | 1.0000 |
| random_replay_30 | 8 | 0.8952 | 0.8761 | 0.6590 | 0.8897 | 0.5033 |
| scaffold_replay_30 | 8 | 0.8832 | 0.8548 | 0.6491 | 0.9101 | 0.4932 |
| ensemble | 8 | 0.8588 | 0.9066 | 0.6838 | 0.8094 | 1.2087 |