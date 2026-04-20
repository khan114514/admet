# Multi-seed ChEMBL 36 Suite Overview

| strategy | mean_fp_roc_auc | std_fp_roc_auc | mean_ood_roc_auc | std_ood_roc_auc | mean_time_rel | std_time_rel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chemotype_coverage_replay_30 | 0.7439 | 0.0024 | 0.5335 | 0.0162 | 0.1653 | 0.0279 |
| ensemble | 0.7866 | 0.0013 | 0.5567 | 0.0039 | 0.2940 | 0.0456 |
| full_retrain | 0.8385 | 0.0010 | 0.5546 | 0.0004 | 1.0000 | 0.0000 |
| random_replay_30 | 0.7335 | 0.0091 | 0.5241 | 0.0140 | 0.1156 | 0.0092 |
| scaffold_replay_30 | 0.7339 | 0.0033 | 0.5158 | 0.0142 | 0.1293 | 0.0067 |
| warm_start | 0.7165 | 0.0044 | 0.5112 | 0.0057 | 0.1872 | 0.1436 |