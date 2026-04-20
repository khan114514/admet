# Multi-seed ChEMBL 36 Suite Overview

| strategy | mean_fp_roc_auc | std_fp_roc_auc | mean_ood_roc_auc | std_ood_roc_auc | mean_time_rel | std_time_rel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chemotype_coverage_replay_30 | 0.8381 | 0.0024 | 0.6015 | 0.0035 | 0.8025 | 0.1284 |
| full_retrain | 0.7910 | 0.0011 | 0.6042 | 0.0012 | 1.0000 | 0.0000 |
| lwf | 0.7719 | 0.0032 | 0.6254 | 0.0025 | 0.3692 | 0.0969 |
| random_replay_30 | 0.8090 | 0.0243 | 0.5944 | 0.0050 | 0.4509 | 0.1054 |
| scaffold_replay_30 | 0.8227 | 0.0240 | 0.5971 | 0.0045 | 0.4870 | 0.1119 |
| warm_start | 0.8438 | 0.0008 | 0.6063 | 0.0024 | 0.2887 | 0.0979 |