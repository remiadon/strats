Rolling 60m correlation with gold 3m forward log return, 1990-12-01 to 2026-07-01.

`null_band95`: pointwise 95% quantile of |rolling corr| between the target and an *independent* AR(1) regressor with the driver's persistence; `share_outside_null95`: fraction of windows beyond it (5% expected by chance).

| driver    |   ar1 |   pos_share |   min |   max |   share_outside_null95 |   null_band95 |   null_median_max_abs |
|:----------|------:|------------:|------:|------:|-----------------------:|--------------:|----------------------:|
| real3m_l0 |  0.98 |        0.69 | -0.46 |  0.53 |                   0.07 |          0.41 |                  0.49 |
| usd_l0    |  0.76 |        0.5  | -0.45 |  0.49 |                   0.08 |          0.38 |                  0.44 |
| cpi_vol6  |  0.91 |        0.64 | -0.48 |  0.55 |                   0.1  |          0.4  |                  0.47 |
| gpr_l1    |  0.78 |        0.76 | -0.31 |  0.51 |                   0.09 |          0.38 |                  0.45 |
| oil_l0    |  0.73 |        0.15 | -0.5  |  0.33 |                   0.03 |          0.37 |                  0.44 |
| m2_l0     |  0.98 |        0.24 | -0.55 |  0.46 |                   0.09 |          0.41 |                  0.49 |
| spx_l0    |  0.74 |        0.46 | -0.3  |  0.45 |                   0.05 |          0.38 |                  0.44 |
| credit_l0 |  0.96 |        0.69 | -0.4  |  0.48 |                   0.04 |          0.4  |                  0.48 |
