# Multi-seed ChEMBL 36 Suite Overview

| strategy | mean_fp_roc_auc | std_fp_roc_auc | mean_ood_roc_auc | std_ood_roc_auc | mean_time_rel | std_time_rel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chemotype_coverage_replay_30 | 0.7491 | 0.0035 | 0.5253 | 0.0043 | 0.1487 | 0.0163 |
| ensemble | 0.7914 | 0.0028 | 0.5652 | 0.0182 | 0.3366 | 0.0264 |
| full_retrain | 0.8429 | 0.0025 | 0.5641 | 0.0028 | 1.0000 | 0.0000 |
| random_replay_30 | 0.7488 | 0.0039 | 0.5319 | 0.0098 | 0.1136 | 0.0195 |
| scaffold_replay_30 | 0.7466 | 0.0029 | 0.5380 | 0.0143 | 0.1161 | 0.0074 |
| warm_start | 0.7225 | 0.0029 | 0.5257 | 0.0041 | 0.1158 | 0.0110 |