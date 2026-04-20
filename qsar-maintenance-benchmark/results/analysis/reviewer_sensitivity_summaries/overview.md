# Reviewer Sensitivity Summaries

## Controller Majority Baseline

{
  "controller_loeo_accuracy": 0.2608695652173913,
  "controller_mean_utility_regret": 0.016224031305354242,
  "majority_strategy": "chemotype_coverage_replay_30",
  "majority_count": 18,
  "num_windows": 46,
  "majority_accuracy": 0.391304347826087
}

## Replay Fraction Representative Summary

 fraction_label             endpoint_id                      strategy  mean_fp_roc_auc  mean_bp_roc_auc  mean_ood_roc_auc
             10  abcb11_bsep_inhibition            scaffold_replay_10         0.618062         0.743888          0.667540
             10  abcb11_bsep_inhibition  chemotype_coverage_replay_10         0.617630         0.743169          0.665397
             10  abcb11_bsep_inhibition              random_replay_10         0.617199         0.745902          0.649458
             10       cyp3a4_inhibition  chemotype_coverage_replay_10         0.734272         0.919019          0.621212
             10       cyp3a4_inhibition            scaffold_replay_10         0.732637         0.909778          0.611441
             10       cyp3a4_inhibition              random_replay_10         0.730488         0.906944          0.608360
             10   herg_kcnh2_inhibition            scaffold_replay_10         0.816104         0.928035          0.481096
             10   herg_kcnh2_inhibition              random_replay_10         0.812571         0.937005          0.476720
             10   herg_kcnh2_inhibition  chemotype_coverage_replay_10         0.804907         0.930086          0.509431
             30  abcb11_bsep_inhibition  chemotype_coverage_replay_30         0.621657         0.744464          0.663571
             30  abcb11_bsep_inhibition              random_replay_30         0.618062         0.744320          0.665370
             30  abcb11_bsep_inhibition            scaffold_replay_30         0.617630         0.741444          0.664153
             30       cyp3a4_inhibition  chemotype_coverage_replay_30         0.747973         0.914852          0.613858
             30       cyp3a4_inhibition            scaffold_replay_30         0.746675         0.909620          0.616304
             30       cyp3a4_inhibition              random_replay_30         0.745544         0.914870          0.608770
             30   herg_kcnh2_inhibition  chemotype_coverage_replay_30         0.828090         0.931280          0.515025
             30   herg_kcnh2_inhibition              random_replay_30         0.819902         0.931952          0.489231
             30   herg_kcnh2_inhibition            scaffold_replay_30         0.817303         0.934594          0.504111
             50  abcb11_bsep_inhibition            scaffold_replay_50         0.618062         0.744751          0.666402
             50  abcb11_bsep_inhibition  chemotype_coverage_replay_50         0.617630         0.736986          0.663413
             50  abcb11_bsep_inhibition              random_replay_50         0.617199         0.744320          0.647989
             50       cyp3a4_inhibition              random_replay_50         0.756739         0.905537          0.600394
             50       cyp3a4_inhibition            scaffold_replay_50         0.754675         0.912093          0.613945
             50       cyp3a4_inhibition  chemotype_coverage_replay_50         0.750359         0.912407          0.618526
             50   herg_kcnh2_inhibition  chemotype_coverage_replay_50         0.835060         0.930932          0.519780
             50   herg_kcnh2_inhibition            scaffold_replay_50         0.826820         0.929912          0.497331
             50   herg_kcnh2_inhibition              random_replay_50         0.824270         0.930167          0.508428

## hERG Threshold Perturbation Summary

threshold_variant                      strategy  mean_fp_roc_auc  mean_bp_roc_auc  mean_ood_roc_auc
      base_0p0log                  full_retrain         0.873095         0.936309          0.534381
      base_0p0log                      ensemble         0.855165         0.900246          0.482022
      base_0p0log  chemotype_coverage_replay_30         0.828090         0.931280          0.515025
      base_0p0log              random_replay_30         0.819902         0.931952          0.489231
      base_0p0log            scaffold_replay_30         0.817303         0.934594          0.504111
     minus_0p5log                  full_retrain         0.908358         0.948781          0.656147
     minus_0p5log              random_replay_30         0.849142         0.953395          0.650144
     minus_0p5log            scaffold_replay_30         0.848107         0.947639          0.646357
     minus_0p5log  chemotype_coverage_replay_30         0.846236         0.938951          0.649820
     minus_0p5log                      ensemble         0.820915         0.934210          0.655925
      plus_0p5log                  full_retrain         0.846963         0.895062          0.533233
      plus_0p5log                      ensemble         0.842114         0.885460          0.461188
      plus_0p5log              random_replay_30         0.821485         0.885917          0.476238
      plus_0p5log  chemotype_coverage_replay_30         0.819771         0.878572          0.476739
      plus_0p5log            scaffold_replay_30         0.804345         0.885888          0.474494
