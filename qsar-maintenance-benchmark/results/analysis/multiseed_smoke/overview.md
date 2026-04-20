# Multi-seed ChEMBL 36 Suite Overview

| strategy | mean_fp_roc_auc | std_fp_roc_auc | mean_ood_roc_auc | std_ood_roc_auc | mean_time_rel | std_time_rel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chemotype_coverage_replay_30 | 0.6217 | 0.0031 | 0.6647 | 0.0006 | 0.4757 | 0.0903 |
| ensemble | 0.7426 | 0.0034 | 0.7058 | 0.0013 | 0.5870 | 0.1188 |
| full_retrain | 0.6160 | 0.0061 | 0.6458 | 0.0029 | 1.0000 | 0.0000 |
| random_replay_30 | 0.6208 | 0.0006 | 0.6638 | 0.0024 | 0.4894 | 0.0135 |
| scaffold_replay_30 | 0.6169 | 0.0012 | 0.6604 | 0.0069 | 0.5908 | 0.0810 |
| warm_start | 0.6156 | 0.0037 | 0.6482 | 0.0114 | 0.4570 | 0.0876 |