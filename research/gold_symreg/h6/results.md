# Gold 6m forward log return: symbolic regression over lagged macro indicators

- samples: 484 months (1986-01-01 to 2026-04-01), 153 features
- GP: {'population_size': 1000, 'generations': 40, 'max_complexity': 15, 'seeds': (0, 1, 2, 3)}
- OOS period: 2001-01-01 onwards, 304 months
- always-long hit rate over the OOS period: 0.697

## Out-of-sample metrics (all folds pooled)

| model           |   R2_oos_vs_mean |   R2_oos_vs_zero |     IC |   hit_rate |   signed_ret_ann |
|:----------------|-----------------:|-----------------:|-------:|-----------:|-----------------:|
| momentum        |            0.034 |            0.077 | -0.098 |      0.546 |            0.048 |
| hist_mean       |            0     |            0.044 | -0.214 |      0.556 |            0.047 |
| ridge           |           -0.011 |            0.033 | -0.046 |      0.549 |            0.043 |
| zero            |           -0.046 |            0     |  0     |    nan     |            0     |
| sr_robust_vol   |           -0.102 |           -0.053 |  0.006 |      0.507 |            0.031 |
| sr_experts_vol  |           -0.139 |           -0.088 | -0.077 |      0.562 |            0.052 |
| sr_top5         |           -0.355 |           -0.295 |  0.169 |      0.52  |            0.022 |
| sr_experts_infl |           -0.374 |           -0.313 |  0.118 |      0.53  |            0.028 |
| sr_robust_infl  |           -0.467 |           -0.402 |  0.089 |      0.493 |            0.011 |
| sr_global       |           -0.495 |           -0.429 |  0.103 |      0.507 |            0.008 |

## OOS R² vs training mean, per test block

| model           |   2001-01-01 |   2006-01-01 |   2011-01-01 |   2016-01-01 |   2021-01-01 |
|:----------------|-------------:|-------------:|-------------:|-------------:|-------------:|
| momentum        |        0.057 |        0.037 |        0.044 |       -0.065 |        0.048 |
| hist_mean       |        0     |        0     |        0     |        0     |        0     |
| ridge           |        0.002 |        0.228 |       -0.461 |       -0.015 |        0.068 |
| zero            |        0.099 |       -0.091 |        0.136 |       -0.156 |       -0.189 |
| sr_robust_vol   |       -0.218 |        0.022 |       -0.202 |       -0.145 |       -0.043 |
| sr_experts_vol  |        0.009 |        0.11  |       -0.7   |       -0.174 |       -0.078 |
| sr_top5         |       -0.386 |        0.064 |       -0.233 |       -0.153 |       -0.849 |
| sr_experts_infl |       -0.942 |       -0.362 |       -0.433 |       -0.155 |       -0.02  |
| sr_robust_infl  |       -1.085 |        0.022 |       -0.202 |       -0.145 |       -0.736 |
| sr_global       |       -1.085 |        0.022 |       -0.217 |       -0.145 |       -0.827 |

## Selected expressions (scaled features in [1, 2] on the inner training window)

| fold       | model                |   complexity |   train_r2 |   val_r2 | expr                                                                                                                                    |
|:-----------|:---------------------|-------------:|-----------:|---------:|:----------------------------------------------------------------------------------------------------------------------------------------|
| 2001-01-01 | sr_global            |            5 |      0.539 |    0.392 | cpi_vol3 + real3m_l6 + unrate_l6 + usd_l1                                                                                               |
| 2001-01-01 | sr_robust_vol        |           15 |      0.711 |    0.342 | base_l2 + cpi_vol3*spx_l0*unrate_l6*usd_l1*pdiv(unrate_l6, term_l1) + cpi_vol6 + indpro_vol3 + mcap_gdp_l2 + real3m_l5 + real3m_vol3    |
| 2001-01-01 | sr_experts_vol_high  |           12 |      0.742 |    0.374 | cpi_l3 + cpi_vol3 + pdiv(base_l0 - cpi_l6*indpro_l5*oil_l0 + spx_l0 + unrate_vol6, cpi_l0)                                              |
| 2001-01-01 | sr_experts_vol_low   |            6 |      0.66  |    0.39  | cpi_vol6 + unrate_l6 + pdiv(usd_l1, term_l1)                                                                                            |
| 2001-01-01 | sr_robust_infl       |            5 |      0.539 |    0.392 | cpi_vol3 + real3m_l6 + unrate_l6 + usd_l1                                                                                               |
| 2001-01-01 | sr_experts_infl_high |            1 |      0.183 |    0.677 | tb3_l5                                                                                                                                  |
| 2001-01-01 | sr_experts_infl_low  |           13 |      0.86  |    0.083 | cpi_vol3 + credit_vol6 + gpr_vol3 + indpro_l6 + oil_l6**2 + real3m_l2 + unrate_l3 + unrate_l5 + unrate_vol3 + usd_l2                    |
| 2006-01-01 | sr_global            |            1 |      0.188 |    0.199 | cpi_vol3                                                                                                                                |
| 2006-01-01 | sr_robust_vol        |            1 |      0.188 |    0.199 | cpi_vol3                                                                                                                                |
| 2006-01-01 | sr_experts_vol_high  |           14 |      0.654 |    0.336 | gpr_l5 + gs10_l0 + indpro_l4 + pdiv(-epu_l5*m2_l0*oil_l6*(-cpi_l6 + cpi_vol3*unrate_l4), term_l0)                                       |
| 2006-01-01 | sr_experts_vol_low   |            1 |      0.255 |    0.177 | -cpi_vol3                                                                                                                               |
| 2006-01-01 | sr_robust_infl       |            1 |      0.188 |    0.199 | cpi_vol3                                                                                                                                |
| 2006-01-01 | sr_experts_infl_high |            1 |      0.194 |   -3.752 | tb3_l5                                                                                                                                  |
| 2006-01-01 | sr_experts_infl_low  |            5 |      0.593 |    0.422 | -oil_l5*(cpi_vol3 + credit_vol6 - usd_l6)                                                                                               |
| 2011-01-01 | sr_global            |            1 |      0.167 |    0.155 | cpi_vol6                                                                                                                                |
| 2011-01-01 | sr_robust_vol        |            2 |      0.288 |    0.15  | -cpi_l6*indpro_l2                                                                                                                       |
| 2011-01-01 | sr_experts_vol_high  |            1 |      0.193 |    0.056 | -unrate_l0                                                                                                                              |
| 2011-01-01 | sr_experts_vol_low   |           13 |      0.524 |    0.303 | cpi_l5 - cpi_vol3*cpi_vol6 - cpi_vol6 + gs10_l0 + indpro_l1 + indpro_l3 + indpro_vol6 + mcap_gdp_l3 + mcap_gdp_vol6 + oil_vol6 + usd_l6 |
| 2011-01-01 | sr_robust_infl       |            2 |      0.288 |    0.15  | -cpi_l6*indpro_l2                                                                                                                       |
| 2011-01-01 | sr_experts_infl_high |           13 |      0.655 |   -0.03  | credit_vol6 + epu_l3 + 3*gpr_l0 - indpro_l0*tb3_l3 + indpro_l5 + real3m_l1 + tb3_vol6 + usd_l0 - usd_l6                                 |
| 2011-01-01 | sr_experts_infl_low  |            2 |      0.362 |    0.165 | -cpi_vol6*m2_l6                                                                                                                         |
| 2016-01-01 | sr_global            |            2 |      0.219 |   -0.151 | -cpi_vol6*gpr_l0                                                                                                                        |
| 2016-01-01 | sr_robust_vol        |            2 |      0.219 |   -0.151 | -cpi_vol6*gpr_l0                                                                                                                        |
| 2016-01-01 | sr_experts_vol_high  |            2 |      0.194 |   -0.121 | -cpi_vol6*gpr_l2                                                                                                                        |
| 2016-01-01 | sr_experts_vol_low   |            2 |      0.271 |   -0.539 | -cpi_vol3*cpi_vol6                                                                                                                      |
| 2016-01-01 | sr_robust_infl       |            2 |      0.219 |   -0.151 | -cpi_vol6*gpr_l0                                                                                                                        |
| 2016-01-01 | sr_experts_infl_high |           15 |      0.452 |    0.158 | cpi_l4*indpro_l3*mcap_gdp_vol3*oil_l0*pdiv(oil_l1, cpi_vol3*gpr_l0*pdiv(cpi_vol6, cpi_l4)) + real3m_l0                                  |
| 2016-01-01 | sr_experts_infl_low  |           15 |      0.573 |    0.116 | cpi_l2 + credit_l5 + credit_l6 - epu_l1 + gpr_l2 + tb3_vol3 + term_vol3 + pdiv(credit_l5*epu_vol3*gpr_l2*oil_l1, usd_vol6)              |
| 2021-01-01 | sr_global            |           15 |      0.28  |    0.073 | -cpi_l3*epu_l2*indpro_l1*indpro_l3*m2_l6*oil_l1*pdiv(cpi_l6, cpi_vol3*credit_l3*credit_vol6*gpr_l1) + real3m_l5                         |
| 2021-01-01 | sr_robust_vol        |            4 |      0.191 |    0.02  | -pdiv(cpi_l5, -cpi_vol3*gpr_l1)                                                                                                         |
| 2021-01-01 | sr_experts_vol_high  |            1 |      0.091 |   -0.056 | credit_l6                                                                                                                               |
| 2021-01-01 | sr_experts_vol_low   |            1 |      0.119 |   -0.229 | cpi_vol3                                                                                                                                |
| 2021-01-01 | sr_robust_infl       |           14 |      0.28  |   -0.011 | -cpi_l5*epu_l2*indpro_l1*m2_l6*pdiv(cpi_l6, cpi_vol3*credit_l3*credit_vol6*gpr_l1) + epu_vol3 + mcap_gdp_l1                             |
| 2021-01-01 | sr_experts_infl_high |           13 |      0.431 |    0.25  | gs10_l4 + m2_l0 + mcap_gdp_l3 + mcap_gdp_vol3 + oil_l3 + term_l0 + pdiv(cpi_l4*indpro_l4*oil_l0, cpi_vol3)                              |
| 2021-01-01 | sr_experts_infl_low  |            2 |      0.199 |    0.148 | -indpro_l6*m2_l6                                                                                                                        |

## Variables used by selected expressions (number of folds)

| var      |   n_folds |
|:---------|----------:|
| cpi      |         5 |
| credit   |         5 |
| indpro   |         5 |
| gpr      |         5 |
| oil      |         5 |
| epu      |         4 |
| mcap_gdp |         4 |
| real3m   |         4 |
| usd      |         4 |
| term     |         4 |
| tb3      |         4 |
| gs10     |         3 |
| unrate   |         3 |
| m2       |         3 |
| base     |         1 |
| spx      |         1 |

## Pareto front refitted on the full sample (for inspection, not validated)

|   complexity |    r2 | expr                                                                                                                  |
|-------------:|------:|:----------------------------------------------------------------------------------------------------------------------|
|            1 | 0.079 | gpr_l1                                                                                                                |
|            2 | 0.09  | -credit_l1*gpr_l1                                                                                                     |
|            3 | 0.123 | pdiv(indpro_l0, gpr_l1)                                                                                               |
|            4 | 0.155 | -credit_l1*gpr_l1*mcap_gdp_l3*real3m_l6                                                                               |
|            5 | 0.175 | -credit_l1*credit_l5*gpr_l1*mcap_gdp_l3*real3m_l6                                                                     |
|            6 | 0.176 | pdiv(-credit_l1*gpr_l1*mcap_gdp_l3*real3m_l6, m2_l6)                                                                  |
|            7 | 0.214 | pdiv(-credit_l1*credit_l5*gpr_l1*mcap_gdp_l3*real3m_l6, m2_l2)                                                        |
|            8 | 0.231 | -gpr_l2*pdiv(-credit_l1*gpr_l1, -cpi_l6*indpro_l1*m2_l4*term_l0)                                                      |
|            9 | 0.232 | pdiv(-credit_l1*gpr_l1, cpi_l6*indpro_l1*m2_l6*term_l0*unrate_vol6)                                                   |
|           10 | 0.245 | -gpr_l2*indpro_vol3*pdiv(-credit_l1*gpr_l1, -cpi_l6*indpro_l4*m2_l4*term_l0*unrate_vol6)                              |
|           11 | 0.246 | -gpr_l2*indpro_vol3*oil_l6*pdiv(-credit_l1*gpr_l1, -cpi_l6*indpro_l3*m2_l4*term_l0*unrate_vol6)                       |
|           13 | 0.251 | credit_l1*gpr_l1*mcap_gdp_l3*real3m_l5*unrate_l0*pdiv(-credit_l1*gpr_l1, -cpi_l6*m2_l4*term_l0*unrate_vol6)           |
|           14 | 0.254 | -credit_l1*gpr_l2*mcap_gdp_l3*real3m_l6*unrate_l0*pdiv(-credit_l1*gpr_l1, cpi_l6*indpro_l1*m2_l4*term_l0*unrate_vol6) |
