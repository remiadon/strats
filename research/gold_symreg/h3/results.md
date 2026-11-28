# Gold 3m forward log return: symbolic regression over lagged macro indicators

- samples: 487 months (1986-01-01 to 2026-07-01), 153 features
- GP: {'population_size': 1000, 'generations': 40, 'max_complexity': 15, 'seeds': (0, 1, 2, 3)}
- OOS period: 2001-01-01 onwards, 307 months
- always-long hit rate over the OOS period: 0.642

## Out-of-sample metrics (all folds pooled)

| model           |   R2_oos_vs_mean |   R2_oos_vs_zero |     IC |   hit_rate |   signed_ret_ann |
|:----------------|-----------------:|-----------------:|-------:|-----------:|-----------------:|
| ridge           |            0.009 |            0.039 | -0.006 |      0.599 |            0.077 |
| hist_mean       |            0     |            0.03  | -0.146 |      0.557 |            0.051 |
| momentum        |           -0.028 |            0.002 | -0.102 |      0.521 |            0.027 |
| zero            |           -0.031 |            0     |  0     |    nan     |            0     |
| sr_robust_vol   |           -0.085 |           -0.053 |  0.054 |      0.521 |            0.014 |
| sr_global       |           -0.085 |           -0.053 |  0.054 |      0.521 |            0.014 |
| sr_top5         |           -0.097 |           -0.064 |  0.095 |      0.596 |            0.059 |
| sr_robust_infl  |           -0.105 |           -0.072 |  0.008 |      0.554 |            0.044 |
| sr_experts_vol  |           -0.105 |           -0.072 |  0.005 |      0.577 |            0.05  |
| sr_experts_infl |           -0.741 |           -0.69  | -0     |      0.511 |            0.007 |

## OOS R² vs training mean, per test block

| model           |   2001-01-01 |   2006-01-01 |   2011-01-01 |   2016-01-01 |   2021-01-01 |
|:----------------|-------------:|-------------:|-------------:|-------------:|-------------:|
| ridge           |        0.056 |        0.137 |       -0.242 |        0.002 |        0.041 |
| hist_mean       |        0     |        0     |        0     |        0     |        0     |
| momentum        |       -0.141 |       -0.044 |        0.003 |       -0.001 |        0.014 |
| zero            |        0.08  |       -0.056 |        0.076 |       -0.083 |       -0.116 |
| sr_robust_vol   |       -0.04  |       -0.127 |       -0.116 |        0.003 |       -0.09  |
| sr_global       |       -0.04  |       -0.127 |       -0.116 |        0.003 |       -0.09  |
| sr_top5         |        0.221 |       -0.204 |       -0.261 |        0.046 |       -0.114 |
| sr_robust_infl  |       -0.04  |       -0.127 |       -0.329 |        0.003 |       -0.009 |
| sr_experts_vol  |       -0.033 |        0.095 |       -0.512 |       -0.255 |        0.023 |
| sr_experts_infl |       -0.406 |       -1.028 |       -0.251 |       -2.136 |       -0.301 |

## Selected expressions (scaled features in [1, 2] on the inner training window)

| fold       | model                |   complexity |   train_r2 |   val_r2 | expr                                                                                                                         |
|:-----------|:---------------------|-------------:|-----------:|---------:|:-----------------------------------------------------------------------------------------------------------------------------|
| 2001-01-01 | sr_global            |            1 |      0.139 |   -0.283 | -oil_l3                                                                                                                      |
| 2001-01-01 | sr_robust_vol        |            1 |      0.139 |   -0.283 | -oil_l3                                                                                                                      |
| 2001-01-01 | sr_experts_vol_high  |            1 |      0.193 |   -0.137 | spx_l0                                                                                                                       |
| 2001-01-01 | sr_experts_vol_low   |            6 |      0.507 |    0.011 | cpi_vol6 + m2_vol6 + spx_l1 + spx_l6 + unrate_l6                                                                             |
| 2001-01-01 | sr_robust_infl       |            1 |      0.139 |   -0.283 | -oil_l3                                                                                                                      |
| 2001-01-01 | sr_experts_infl_high |            1 |      0.214 |  -17.649 | m2_vol6                                                                                                                      |
| 2001-01-01 | sr_experts_infl_low  |           15 |      0.824 |   -0.408 | ff_vol3 + gpr_l0 + gpr_l2*pdiv(gpr_vol3*oil_l1*spx_l1, oil_l3) + gpr_vol6 + oil_l6 + spx_l0 + usd_l2                         |
| 2006-01-01 | sr_global            |            1 |      0.095 |    0.32  | cpi_vol6                                                                                                                     |
| 2006-01-01 | sr_robust_vol        |            1 |      0.095 |    0.32  | cpi_vol6                                                                                                                     |
| 2006-01-01 | sr_experts_vol_high  |           13 |      0.328 |    0.022 | cpi_vol6 + ff_vol3*spx_l0 + m2_vol6 + oil_l6 + spx_l0 + spx_l6 + unrate_l3 + unrate_vol6 + usd_l1 + usd_l3                   |
| 2006-01-01 | sr_experts_vol_low   |            1 |      0.194 |    0.29  | -cpi_vol6                                                                                                                    |
| 2006-01-01 | sr_robust_infl       |            1 |      0.095 |    0.32  | cpi_vol6                                                                                                                     |
| 2006-01-01 | sr_experts_infl_high |            8 |      0.58  |    0.517 | m2_vol6 + real3m_vol6 + pdiv(spx_l0 + spx_l5, cpi_l0)                                                                        |
| 2006-01-01 | sr_experts_infl_low  |            5 |      0.352 |   -0.112 | -base_l2*credit_l6*gpr_l2*spx_l6*usd_l3                                                                                      |
| 2011-01-01 | sr_global            |            2 |      0.145 |    0.131 | -cpi_vol6*gpr_l2                                                                                                             |
| 2011-01-01 | sr_robust_vol        |            2 |      0.145 |    0.131 | -cpi_vol6*gpr_l2                                                                                                             |
| 2011-01-01 | sr_experts_vol_high  |            3 |      0.165 |    0.215 | pdiv(cpi_l0, real3m_vol6)                                                                                                    |
| 2011-01-01 | sr_experts_vol_low   |           12 |      0.427 |    0.242 | -cpi_l0 + cpi_vol6*usd_l3 + cpi_vol6 + gpr_l1 + oil_l6 + spx_l6 + term_vol6 + unrate_l6 - 2                                  |
| 2011-01-01 | sr_robust_infl       |           15 |      0.354 |   -0.023 | ff_vol3 + gpr_l2*oil_l6*spx_l6*usd_l2*pdiv(cpi_vol6, cpi_l0) + indpro_l2 + real3m_vol3 + term_vol6 + unrate_l3 + unrate_vol6 |
| 2011-01-01 | sr_experts_infl_high |           14 |      0.502 |   -0.017 | cpi_l2 + gpr_l2 + gpr_l3 + real3m_l6 + usd_l2*usd_l4*pdiv(gpr_l0, indpro_vol6*real3m_l2*usd_l6)                              |
| 2011-01-01 | sr_experts_infl_low  |            1 |      0.153 |   -0.125 | -cpi_vol6                                                                                                                    |
| 2016-01-01 | sr_global            |            2 |      0.143 |   -0.07  | -cpi_vol6*gpr_l2                                                                                                             |
| 2016-01-01 | sr_robust_vol        |            2 |      0.143 |   -0.07  | -cpi_vol6*gpr_l2                                                                                                             |
| 2016-01-01 | sr_experts_vol_high  |            4 |      0.179 |    0.001 | -cpi_l0 + gpr_l2 + indpro_vol3                                                                                               |
| 2016-01-01 | sr_experts_vol_low   |            3 |      0.241 |   -0.215 | -cpi_vol6*gpr_l1*spx_l6                                                                                                      |
| 2016-01-01 | sr_robust_infl       |            2 |      0.143 |   -0.07  | -cpi_vol6*gpr_l2                                                                                                             |
| 2016-01-01 | sr_experts_infl_high |           15 |      0.401 |    0.472 | epu_l3 + real3m_l5 + pdiv(gpr_l1*oil_l6*spx_l6*usd_l3*pdiv(cpi_vol6, cpi_l5*m2_l0), gs10_l0)                                 |
| 2016-01-01 | sr_experts_infl_low  |           15 |      0.466 |   -0.187 | cpi_l3*gpr_l2*unrate_vol6 + credit_l5 + credit_vol3 + 3*oil_l2 + oil_l5 + tb3_vol3 + pdiv(base_l5, epu_l2)                   |
| 2021-01-01 | sr_global            |           14 |      0.211 |   -0.146 | -cpi_l0 + epu_vol6 + gpr_l1 + gpr_vol3 + term_vol6 + pdiv(base_l6*cpi_vol6*gpr_l1*gpr_l3*indpro_vol3, epu_l2)                |
| 2021-01-01 | sr_robust_vol        |           14 |      0.211 |   -0.146 | -cpi_l0 + epu_vol6 + gpr_l1 + gpr_vol3 + term_vol6 + pdiv(base_l6*cpi_vol6*gpr_l1*gpr_l3*indpro_vol3, epu_l2)                |
| 2021-01-01 | sr_experts_vol_high  |            2 |      0.123 |   -0.422 | -gpr_l2*indpro_vol3                                                                                                          |
| 2021-01-01 | sr_experts_vol_low   |            2 |      0.113 |   -0.024 | -cpi_vol6*gpr_l1                                                                                                             |
| 2021-01-01 | sr_robust_infl       |            1 |      0.065 |   -0.329 | indpro_vol3                                                                                                                  |
| 2021-01-01 | sr_experts_infl_high |            4 |      0.237 |   -0.062 | cpi_l6 - cpi_vol6*indpro_vol6                                                                                                |
| 2021-01-01 | sr_experts_infl_low  |            1 |      0.106 |   -0.014 | term_vol6                                                                                                                    |

## Variables used by selected expressions (number of folds)

| var    |   n_folds |
|:-------|----------:|
| cpi    |         5 |
| gpr    |         5 |
| spx    |         4 |
| oil    |         4 |
| usd    |         4 |
| unrate |         4 |
| ff     |         3 |
| base   |         3 |
| real3m |         3 |
| m2     |         3 |
| indpro |         3 |
| credit |         2 |
| term   |         2 |
| epu    |         2 |
| gs10   |         1 |
| tb3    |         1 |

## Pareto front refitted on the full sample (for inspection, not validated)

|   complexity |    r2 | expr                                                                                                                          |
|-------------:|------:|:------------------------------------------------------------------------------------------------------------------------------|
|            1 | 0.051 | gpr_l2                                                                                                                        |
|            2 | 0.076 | -gpr_l2*indpro_vol3                                                                                                           |
|            3 | 0.082 | pdiv(indpro_l0, gpr_l2)                                                                                                       |
|            4 | 0.09  | pdiv(-gpr_l2*indpro_vol3, m2_l4)                                                                                              |
|            5 | 0.102 | pdiv(-cpi_vol6*gpr_l1*indpro_vol3, m2_l5)                                                                                     |
|            6 | 0.113 | cpi_l0 - cpi_vol6*gpr_l1*indpro_vol3 + m2_l3                                                                                  |
|            7 | 0.133 | cpi_l6 - credit_l5 - gpr_l2*indpro_vol3 + m2_l5 + oil_l0                                                                      |
|            8 | 0.136 | -tb3_l4*(cpi_l0 - cpi_vol6*gpr_l1*indpro_vol3 - epu_vol6 + m2_l3)                                                             |
|            9 | 0.147 | -tb3_l0*tb3_l2*(cpi_l0 - cpi_vol6*gpr_l1*indpro_vol3 - epu_vol6 + m2_l3)                                                      |
|           10 | 0.149 | -base_l6*(cpi_l0 - gpr_l2*indpro_vol3 + pdiv(-epu_vol6, m2_l3*term_l6))                                                       |
|           11 | 0.157 | cpi_l0 + cpi_l6 - cpi_vol6*gpr_l1*indpro_vol3 - gpr_l2 + indpro_l5 + m2_l2 + oil_l0 + term_l6                                 |
|           12 | 0.167 | cpi_l6 - gpr_l2*indpro_vol3 + m2_l1 + oil_l0 + pdiv(-cpi_vol6*gpr_l1, cpi_l0*term_l6)                                         |
|           13 | 0.168 | -credit_l6*oil_l6*real3m_l4*tb3_vol3*(cpi_l0 - gpr_l2*indpro_vol3 + pdiv(-epu_vol6, m2_l3*term_l6))                           |
|           14 | 0.18  | cpi_l0 + cpi_l6 - cpi_vol6*gpr_l1*indpro_vol3 - gpr_l2*indpro_vol3 + indpro_l6 + m2_l3 + oil_l0 + oil_vol6 + term_l3 + usd_l6 |
