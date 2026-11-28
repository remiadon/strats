# Gold 6m forward log return: weekly kernels, momentum base, symbolic switching regression

- 466 monthly samples (1987-07-01 to 2026-04-01), weekly grid of 2135 Fridays, 19 channels, 213 initial terminals
- GP: {'population_size': 800, 'generations': 30, 'max_complexity': 15, 'seeds': (0, 1, 2, 3)}; EM: {'population_size': 400, 'generations': 20, 'max_complexity': 12, 'seeds': (0, 1, 2, 3)}, 3 iterations
- OOS: 2001-01-01 onwards, 304 months, always-long hit rate 0.697

## Out-of-sample metrics (pooled)

| model        |   R2_oos_vs_mean |   R2_oos_vs_zero |     IC |   hit_rate |   signed_ret_ann |
|:-------------|-----------------:|-----------------:|-------:|-----------:|-----------------:|
| momentum     |            0.025 |            0.015 | -0.123 |      0.513 |            0.028 |
| hist_mean    |            0     |           -0.009 | -0.202 |      0.556 |            0.047 |
| sr_ts        |           -0.13  |           -0.141 | -0.178 |      0.539 |            0.033 |
| sr_ts_nobase |           -0.221 |           -0.232 | -0.21  |      0.493 |            0.008 |
| sr_switch    |           -0.286 |           -0.298 | -0.276 |      0.464 |           -0.01  |

## OOS R² vs training mean, per test block

| model        |   2001-01-01 |   2006-01-01 |   2011-01-01 |   2016-01-01 |   2021-01-01 |
|:-------------|-------------:|-------------:|-------------:|-------------:|-------------:|
| momentum     |        0.015 |        0.055 |        0.025 |       -0.072 |        0.042 |
| hist_mean    |        0     |        0     |        0     |        0     |        0     |
| sr_ts        |       -0.197 |        0.022 |       -0.702 |       -0.123 |        0.138 |
| sr_ts_nobase |        0.021 |       -0.413 |       -0.811 |       -0.259 |        0.131 |
| sr_switch    |       -0.142 |       -0.229 |       -0.714 |       -0.215 |       -0.219 |

## Selected models

| fold       | model        | expr                                                                                                                                                                                                                                                                                                                                                                                                        |   complexity |   train_r2 |   val_r2 |
|:-----------|:-------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------:|-----------:|---------:|
| 2001-01-01 | sr_ts_nobase | ews1__usd__104                                                                                                                                                                                                                                                                                                                                                                                              |            2 |      0.403 |   -1.892 |
| 2001-01-01 | sr_ts        | 2*ews1__usd__104 + lag__unrate__26 + vol__cpi__23 + vol__nfci__26                                                                                                                                                                                                                                                                                                                                           |           11 |      0.713 |   -0.306 |
| 2001-01-01 | sr_switch    | Piecewise((0.03034*ews1__usd__104*haar__epu__10*haar__usd__17*pdiv(haar__usd__17, lag__gpr__21) + 0.1346*mom - 0.1077, ews1__real3m__13*haar__m2__26 < 2.103), (-0.007148*ews2__epu__gold__17.2*haar__gold__4*vol__usd__38 - 0.007148*haar__epu__6 - 0.007148*haar__oil__17 + 0.05408*mom + 0.0001911, True))                                                                                               |          nan |    nan     |   -0.949 |
| 2006-01-01 | sr_ts_nobase | pdiv(haar__usd__13, real3m)                                                                                                                                                                                                                                                                                                                                                                                 |            4 |      0.186 |    0.558 |
| 2006-01-01 | sr_ts        | real3m                                                                                                                                                                                                                                                                                                                                                                                                      |            1 |      0.059 |    0.389 |
| 2006-01-01 | sr_switch    | Piecewise((0.204*mom + 0.154*vol__credit__52*pdiv(haar__usd__13, ews1__m2__33.6*vol__term__52) - 0.1578, vol__m2__35*pdiv(nfci, vol__indpro__26) < 1.443), (-0.09422*haar__real3m__15 - 0.09422*haar__tb3__4 + 0.09422*haar__usd__10 + 0.01584*mom - 0.09422*nfci - 0.09422*vol__oil__20 - 0.09422*vol__usd__39 + 0.581, True))                                                                             |          nan |    nan     |   -0.12  |
| 2011-01-01 | sr_ts_nobase | -ews1__indpro__4*tb3                                                                                                                                                                                                                                                                                                                                                                                        |            3 |      0.287 |    0.219 |
| 2011-01-01 | sr_ts        | -haar__indpro__11*tb3                                                                                                                                                                                                                                                                                                                                                                                       |            3 |      0.292 |    0.211 |
| 2011-01-01 | sr_switch    | Piecewise((0.5729*mom + 0.404*pdiv(haar__claims__23, ews1__m2__14.6*ews2__cpi__gold__39*ews2__gold__claims__4.94*ews2__gold__epu__6.48) - 0.1403, ews1__tb3__98.3*ews2__nasdaq__gold__104*real3m*vol__indpro__28 > 4.839), (0.07912*ews2__claims__gold__30.6 + 0.07912*ews2__gold__m2__19.5 + 0.07912*ews2__gold__usd__4.88 + 0.07912*haar__usd__10 + 0.07912*lag__credit__24 - 0.2583*mom - 0.5243, True)) |          nan |    nan     |   -0.365 |
| 2016-01-01 | sr_ts_nobase | ews2__usd__gold__52*pdiv(-gs10 + lag__gpr__4 + vol__cpi__23, lag__epu__4) + haar__cpi__10                                                                                                                                                                                                                                                                                                                   |           15 |      0.448 |   -0.451 |
| 2016-01-01 | sr_ts        | ews2__real3m__gold__52 + pdiv(gpr, lag__gs10__23) + 2                                                                                                                                                                                                                                                                                                                                                       |            8 |      0.375 |   -1.337 |
| 2016-01-01 | sr_switch    | Piecewise((-0.2604*ews2__oil__gold__10.2 - 0.2604*lag__cpi_yoy__19 + 0.1171*mom - 0.2604*vol__indpro__30 - 0.2604*pdiv(ews2__gpr__gold__6.5, haar__gpr__18) + 1.407, ews1__indpro__96.6 + ews1__mcap_gdp__104 + vol__gs10__52 > 4.388), (0.08917*mom - 0.1869*vol__cpi_yoy__29*pdiv(lag__cpi_yoy__20, ews2__real3m__gold__46.8*mcap_gdp*vol__cpi__25) + 0.1702, True))                                      |          nan |    nan     |   -1.927 |
| 2021-01-01 | sr_ts_nobase | gpr                                                                                                                                                                                                                                                                                                                                                                                                         |            1 |      0.062 |    0.029 |
| 2021-01-01 | sr_ts        | gpr                                                                                                                                                                                                                                                                                                                                                                                                         |            1 |      0.049 |   -0.006 |
| 2021-01-01 | sr_switch    | Piecewise((-0.2042*haar__indpro__10 - 0.2042*lag__nfci__13 - 0.1658*mom - 0.2042*pdiv(lag__cpi_yoy__20, vol__cpi_yoy__52) + 0.8901, ews1__credit__12.2 + ews1__gold__26 + ews1__oil__86.8 + vol__oil__52 > 5.563), (0.04806*mom + 0.5458*pdiv(gpr*lag__gpr__5, ews2__nasdaq__gold__69.2*haar__m2__26*lag__term__24) - 0.3066, True))                                                                        |          nan |    nan     |   -0.464 |

## Learnt kernel parameters in the selected models

| fold       | model        | kernel   | channels    |   param |
|:-----------|:-------------|:---------|:------------|--------:|
| 2001-01-01 | sr_ts_nobase | ews1     | usd         |  104    |
| 2001-01-01 | sr_ts        | ews1     | usd         |  104    |
| 2001-01-01 | sr_ts        | lag      | unrate      |   26    |
| 2001-01-01 | sr_ts        | vol      | cpi         |   23    |
| 2001-01-01 | sr_ts        | vol      | nfci        |   26    |
| 2001-01-01 | sr_switch    | ews1     | real3m      |   13    |
| 2001-01-01 | sr_switch    | ews1     | usd         |  104    |
| 2001-01-01 | sr_switch    | ews2     | epu,gold    |   17.2  |
| 2001-01-01 | sr_switch    | haar     | epu         |   10    |
| 2001-01-01 | sr_switch    | haar     | epu         |    6    |
| 2001-01-01 | sr_switch    | haar     | gold        |    4    |
| 2001-01-01 | sr_switch    | haar     | m2          |   26    |
| 2001-01-01 | sr_switch    | haar     | oil         |   17    |
| 2001-01-01 | sr_switch    | haar     | usd         |   17    |
| 2001-01-01 | sr_switch    | lag      | gpr         |   21    |
| 2001-01-01 | sr_switch    | vol      | usd         |   38    |
| 2006-01-01 | sr_ts_nobase | haar     | usd         |   13    |
| 2006-01-01 | sr_switch    | ews1     | m2          |   33.6  |
| 2006-01-01 | sr_switch    | haar     | real3m      |   15    |
| 2006-01-01 | sr_switch    | haar     | tb3         |    4    |
| 2006-01-01 | sr_switch    | haar     | usd         |   10    |
| 2006-01-01 | sr_switch    | haar     | usd         |   13    |
| 2006-01-01 | sr_switch    | vol      | credit      |   52    |
| 2006-01-01 | sr_switch    | vol      | indpro      |   26    |
| 2006-01-01 | sr_switch    | vol      | m2          |   35    |
| 2006-01-01 | sr_switch    | vol      | oil         |   20    |
| 2006-01-01 | sr_switch    | vol      | term        |   52    |
| 2006-01-01 | sr_switch    | vol      | usd         |   39    |
| 2011-01-01 | sr_ts_nobase | ews1     | indpro      |    4    |
| 2011-01-01 | sr_ts        | haar     | indpro      |   11    |
| 2011-01-01 | sr_switch    | ews1     | m2          |   14.6  |
| 2011-01-01 | sr_switch    | ews1     | tb3         |   98.3  |
| 2011-01-01 | sr_switch    | ews2     | claims,gold |   30.6  |
| 2011-01-01 | sr_switch    | ews2     | cpi,gold    |   39    |
| 2011-01-01 | sr_switch    | ews2     | gold,claims |    4.94 |
| 2011-01-01 | sr_switch    | ews2     | gold,epu    |    6.48 |
| 2011-01-01 | sr_switch    | ews2     | gold,m2     |   19.5  |
| 2011-01-01 | sr_switch    | ews2     | gold,usd    |    4.88 |
| 2011-01-01 | sr_switch    | ews2     | nasdaq,gold |  104    |
| 2011-01-01 | sr_switch    | haar     | claims      |   23    |
| 2011-01-01 | sr_switch    | haar     | usd         |   10    |
| 2011-01-01 | sr_switch    | lag      | credit      |   24    |
| 2011-01-01 | sr_switch    | vol      | indpro      |   28    |
| 2016-01-01 | sr_ts_nobase | ews2     | usd,gold    |   52    |
| 2016-01-01 | sr_ts_nobase | haar     | cpi         |   10    |
| 2016-01-01 | sr_ts_nobase | lag      | epu         |    4    |
| 2016-01-01 | sr_ts_nobase | lag      | gpr         |    4    |
| 2016-01-01 | sr_ts_nobase | vol      | cpi         |   23    |
| 2016-01-01 | sr_ts        | ews2     | real3m,gold |   52    |
| 2016-01-01 | sr_ts        | lag      | gs10        |   23    |
| 2016-01-01 | sr_switch    | ews1     | indpro      |   96.6  |
| 2016-01-01 | sr_switch    | ews1     | mcap_gdp    |  104    |
| 2016-01-01 | sr_switch    | ews2     | gpr,gold    |    6.5  |
| 2016-01-01 | sr_switch    | ews2     | oil,gold    |   10.2  |
| 2016-01-01 | sr_switch    | ews2     | real3m,gold |   46.8  |
| 2016-01-01 | sr_switch    | haar     | gpr         |   18    |
| 2016-01-01 | sr_switch    | lag      | cpi_yoy     |   19    |
| 2016-01-01 | sr_switch    | lag      | cpi_yoy     |   20    |
| 2016-01-01 | sr_switch    | vol      | cpi         |   25    |
| 2016-01-01 | sr_switch    | vol      | cpi_yoy     |   29    |
| 2016-01-01 | sr_switch    | vol      | gs10        |   52    |
| 2016-01-01 | sr_switch    | vol      | indpro      |   30    |
| 2021-01-01 | sr_switch    | ews1     | credit      |   12.2  |
| 2021-01-01 | sr_switch    | ews1     | gold        |   26    |
| 2021-01-01 | sr_switch    | ews1     | oil         |   86.8  |
| 2021-01-01 | sr_switch    | ews2     | nasdaq,gold |   69.2  |
| 2021-01-01 | sr_switch    | haar     | indpro      |   10    |
| 2021-01-01 | sr_switch    | haar     | m2          |   26    |
| 2021-01-01 | sr_switch    | lag      | cpi_yoy     |   20    |
| 2021-01-01 | sr_switch    | lag      | gpr         |    5    |
| 2021-01-01 | sr_switch    | lag      | nfci        |   13    |
| 2021-01-01 | sr_switch    | lag      | term        |   24    |
| 2021-01-01 | sr_switch    | vol      | cpi_yoy     |   52    |
| 2021-01-01 | sr_switch    | vol      | oil         |   52    |
