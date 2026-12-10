# Week 13 analyses (in silico)

## Maintenance TIR by insulin-sensitivity tertile (median)

Tertile 1 = lowest insulin sensitivity (most insulin resistant).

| policy_id          |   si_tertile |   n |   maintenance_tir |   full_tbr70 |   final_dose_u_per_kg |   time_to_target_days |   share_patients_gain_pos |
|:-------------------|-------------:|----:|------------------:|-------------:|----------------------:|----------------------:|--------------------------:|
| ppo_rstar_shield   |            1 |  10 |             0.565 |        0.001 |                 0.763 |                25.370 |                   nan     |
| ppo_rstar_shield   |            2 |  10 |             0.595 |        0.004 |                 0.552 |                19.320 |                   nan     |
| ppo_rstar_shield   |            3 |  10 |             0.588 |        0.005 |                 0.503 |                23.210 |                   nan     |
| b2_treat_to_target |            1 |  10 |             0.547 |        0.000 |                 0.665 |                42.200 |                   nan     |
| b2_treat_to_target |            2 |  10 |             0.566 |        0.000 |                 0.512 |                30.500 |                   nan     |
| b2_treat_to_target |            3 |  10 |             0.557 |        0.000 |                 0.483 |                32.350 |                   nan     |
| gain_vs_b2         |            1 |  10 |             0.024 |      nan     |               nan     |               nan     |                     1.000 |
| gain_vs_b2         |            2 |  10 |             0.014 |      nan     |               nan     |               nan     |                     1.000 |
| gain_vs_b2         |            3 |  10 |             0.018 |      nan     |               nan     |               nan     |                     0.800 |

## Final dose (U) by tertile, median

| policy             |    1 |    2 |    3 |
|:-------------------|-----:|-----:|-----:|
| b2_treat_to_target | 61.0 | 41.0 | 46.0 |
| ppo_rstar_shield   | 72.6 | 44.8 | 49.6 |

## Generalization: full-period TIR (median over patients, median over 5 seeds)

| config           |   train_full_tir |   val_full_tir |   test_full_tir |   train_full_tbr70 |   val_full_tbr70 |   test_full_tbr70 |
|:-----------------|-----------------:|---------------:|----------------:|-------------------:|-----------------:|------------------:|
| ppo_r1           |            0.572 |          0.607 |           0.569 |              0.003 |            0.003 |             0.002 |
| ppo_r2           |            0.570 |          0.605 |           0.567 |              0.002 |            0.003 |             0.002 |
| ppo_r3           |            0.545 |          0.595 |           0.535 |              0.000 |            0.000 |             0.000 |
| ppo_rstar_shield |            0.555 |          0.604 |           0.548 |              0.003 |            0.003 |             0.004 |

## SO3 (ii): dose change at matched fasting glucose, lowest minus highest rho_SI tertile (U/week)

| policy             | fasting_bin   |   n_low |   n_high |   low_si_u_per_week |   high_si_u_per_week |   diff |   ci_low |   ci_high | ci_excludes_zero   |
|:-------------------|:--------------|--------:|---------:|--------------------:|---------------------:|-------:|---------:|----------:|:-------------------|
| ppo_rstar_shield   | 100-130       |      10 |       10 |                6.66 |                 8.32 |  -1.66 |    -3.58 |      0.14 | False              |
| ppo_rstar_shield   | 130-180       |      10 |       10 |                9.48 |                 9.55 |  -0.07 |    -1.66 |      1.69 | False              |
| ppo_rstar_shield   | >180          |       7 |       10 |               12.57 |                12.74 |  -0.17 |    -5.42 |      6.14 | False              |
| b2_treat_to_target | 100-130       |      10 |       10 |                1.39 |                 1.00 |   0.40 |    -0.10 |      0.87 | False              |
| b2_treat_to_target | 130-180       |      10 |       10 |                4.58 |                 5.28 |  -0.70 |    -2.04 |      0.64 | False              |
| b2_treat_to_target | >180          |       7 |       10 |                6.23 |                 4.76 |   1.47 |    -1.54 |      4.23 | False              |

## SO3 (iii): generalization gap, test minus training patients (mean, 95 % bootstrap CI)

| config           | metric     |   test_minus_train |   ci_low |   ci_high |
|:-----------------|:-----------|-------------------:|---------:|----------:|
| ppo_r1           | full_tir   |            -0.0046 |  -0.0608 |    0.0531 |
| ppo_r1           | full_tbr70 |             0.0005 |  -0.0043 |    0.0060 |
| ppo_r2           | full_tir   |            -0.0048 |  -0.0604 |    0.0525 |
| ppo_r2           | full_tbr70 |             0.0003 |  -0.0066 |    0.0077 |
| ppo_r3           | full_tir   |            -0.0043 |  -0.0565 |    0.0501 |
| ppo_r3           | full_tbr70 |             0.0003 |  -0.0001 |    0.0009 |
| ppo_rstar_shield | full_tir   |            -0.0026 |  -0.0590 |    0.0561 |
| ppo_rstar_shield | full_tbr70 |             0.0001 |  -0.0011 |    0.0014 |

## Secondary outcomes on the test cohort (median per patient)

| policy_id          |   time_to_target_days |   dose_changes_per_week |   final_dose_u_per_kg |   overbasalization_dose |   nocturnal_tbr70 |   full_gmi |   full_tar250 |   shield_rate |
|:-------------------|----------------------:|------------------------:|----------------------:|------------------------:|------------------:|-----------:|--------------:|--------------:|
| b0_fixed           |                 0.600 |                   0.000 |                 0.200 |                   0.000 |             0.000 |      8.312 |         0.225 |         0.000 |
| b1_atlantus        |                40.050 |                   2.042 |                 0.509 |                   0.600 |             0.000 |      7.611 |         0.116 |         0.000 |
| b2_treat_to_target |                33.400 |                   0.485 |                 0.514 |                   0.800 |             0.000 |      7.502 |         0.115 |         0.000 |
| b3_insight         |                26.000 |                   4.910 |                 0.521 |                   0.650 |             0.000 |      7.497 |         0.108 |         0.000 |
| ppo_r1             |                21.680 |                   3.657 |                 0.631 |                   1.000 |             0.015 |      7.265 |         0.093 |         0.000 |
| ppo_r2             |                21.680 |                   2.995 |                 0.598 |                   1.000 |             0.012 |      7.283 |         0.094 |         0.000 |
| ppo_r3             |                21.960 |                   4.089 |                 0.538 |                   0.800 |             0.000 |      7.471 |         0.112 |         0.000 |
| ppo_rstar_shield   |                21.610 |                   1.645 |                 0.591 |                   0.900 |             0.007 |      7.340 |         0.097 |         0.499 |

Figures: `figures/dose_by_fpg_tertile.png`, `figures/dose_trajectory.png`.
