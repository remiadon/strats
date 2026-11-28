# Gold 6m forward log return: weekly kernels, momentum base, symbolic switching regression

- 466 monthly samples (1987-07-01 to 2026-04-01), weekly grid of 2135 Fridays, 19 channels, 213 initial terminals
- GP: {'population_size': 800, 'generations': 30, 'max_complexity': 15, 'seeds': (0, 1, 2, 3)}; EM: {'population_size': 400, 'generations': 20, 'max_complexity': 7, 'seeds': (0, 1, 2, 3)}, 3 iterations, gate max complexity 5, expert parsimony 0.01, recurrence True
- OOS: 2001-01-01 onwards, 304 months, always-long hit rate 0.697

## Out-of-sample metrics (pooled)

| model        |   R2_oos_vs_mean |   R2_oos_vs_zero |     IC |   hit_rate |   signed_ret_ann |
|:-------------|-----------------:|-----------------:|-------:|-----------:|-----------------:|
| momentum     |            0.025 |            0.015 | -0.123 |      0.513 |            0.028 |
| hist_mean    |            0     |           -0.009 | -0.202 |      0.556 |            0.047 |
| sr_ts_nobase |           -0.093 |           -0.104 | -0.251 |      0.569 |            0.042 |
| sr_ts        |           -0.175 |           -0.187 | -0.143 |      0.539 |            0.03  |
| sr_switch    |           -0.284 |           -0.297 | -0.273 |      0.408 |           -0.04  |

## OOS R² vs training mean, per test block

| model        |   2001-01-01 |   2006-01-01 |   2011-01-01 |   2016-01-01 |   2021-01-01 |
|:-------------|-------------:|-------------:|-------------:|-------------:|-------------:|
| momentum     |        0.015 |        0.055 |        0.025 |       -0.072 |        0.042 |
| hist_mean    |        0     |        0     |        0     |        0     |        0     |
| sr_ts_nobase |        0.048 |        0.057 |       -0.912 |       -0.022 |        0.131 |
| sr_ts        |       -0.18  |       -0.025 |       -0.963 |       -0.074 |        0.138 |
| sr_switch    |       -0.022 |       -0.374 |       -0.452 |       -0.08  |       -0.398 |

## Selected models

| fold       | model        | expr                                                                                                                                                                                                                                                                        |   complexity |   train_r2 |   val_r2 |
|:-----------|:-------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------:|-----------:|---------:|
| 2001-01-01 | sr_ts_nobase | -ews1__credit__14.1*ews1__usd__95.7*haar__cpi_yoy__13*haar__usd__14 + tb3                                                                                                                                                                                                   |           10 |      0.642 |   -1.819 |
| 2001-01-01 | sr_ts        | 2*ews1__usd__104 + ews2__gpr__gold__8.18 + lag__unrate__26 + vol__cpi__26 + vol__nfci__26 + 2                                                                                                                                                                               |           14 |      0.731 |   -0.458 |
| 2001-01-01 | sr_switch    | Piecewise((0.07528*ews1__usd__104*ews2__claims__gold__20.6*vol__cpi__27 + 0.1964*mom - 0.225, pdiv(haar__usd__20, haar__m2__18) > 1.163), (-0.03472*haar__cpi__5 - 0.03472*haar__gold__4 + 0.0904*mom - 0.03472*vol__usd__37 + 0.1126, True))                               |          nan |    nan     |   -0.754 |
| 2006-01-01 | sr_ts_nobase | real3m                                                                                                                                                                                                                                                                      |            1 |      0.057 |    0.389 |
| 2006-01-01 | sr_ts        | -credit*haar__usd__15                                                                                                                                                                                                                                                       |            3 |      0.19  |    0.395 |
| 2006-01-01 | sr_switch    | Piecewise((-0.1753*ews2__cpi__gold__11.2 + 0.1753*ews2__gs10__gold__24.3 + 0.301*mom - 0.1753*vol__gs10__23 + 0.1156, pdiv(vol__indpro__30, vol__gs10__17) > 1.279), (-0.04069*ews1__gold__83.6 - 0.04069*haar__tb3__4 + 0.2098*mom - 0.04069*vol__oil__22 + 0.2037, True)) |          nan |    nan     |   -0.68  |
| 2011-01-01 | sr_ts_nobase | tb3                                                                                                                                                                                                                                                                         |            1 |      0.229 |    0.195 |
| 2011-01-01 | sr_ts        | tb3                                                                                                                                                                                                                                                                         |            1 |      0.206 |    0.187 |
| 2011-01-01 | sr_switch    | Piecewise((-0.01574*haar__cpi_yoy__13 - 0.01574*lag__gpr__8 + 0.3892*mom + 0.01574*vol__term__39 + 0.01582, vol__indpro__27*pdiv(-vol__indpro__27, credit) < -1.649), (-0.06906*mom + 0.05141*vol__usd__52*pdiv(ews1__usd__104, real3m) - 0.04927, True))                   |          nan |    nan     |   -0.71  |
| 2016-01-01 | sr_ts_nobase | ews1__indpro__78 + ews2__epu__gold__52 + lag__gs10__20                                                                                                                                                                                                                      |            7 |      0.348 |   -1     |
| 2016-01-01 | sr_ts        | ews1__cpi__6.5 + ews2__real3m__gold__45.4 + gpr - lag__gs10__25                                                                                                                                                                                                             |            8 |      0.401 |   -1.18  |
| 2016-01-01 | sr_switch    | Piecewise((-0.2657*ews2__oil__gold__13 - 0.2657*lag__cpi_yoy__23 + 0.3438*mom - 0.2657*vol__indpro__28 + 1.114, pdiv(real3m, vol__cpi__52) > 1.32), (-0.007441*ews1__oil__52*lag__cpi_yoy__17*lag__gs10__20*term + 0.04211*mom + 0.07607, True))                            |          nan |    nan     |   -2.977 |
| 2021-01-01 | sr_ts_nobase | gpr                                                                                                                                                                                                                                                                         |            1 |      0.062 |    0.029 |
| 2021-01-01 | sr_ts        | gpr                                                                                                                                                                                                                                                                         |            1 |      0.049 |   -0.006 |
| 2021-01-01 | sr_switch    | Piecewise((-0.228*mom - 0.4811*pdiv(lag__nfci__13, vol__cpi_yoy__52) + 0.4913, ews1__unrate__80.2 > 1.236), (-0.05458*haar__m2__17 - 0.05458*lag__epu__4 - 0.05458*lag__term__24 + 0.1269*mom + 0.2321, True))                                                              |          nan |    nan     |   -1.297 |

## Learnt kernel parameters in the selected models

| fold       | model        | kernel   | channels    |   param |
|:-----------|:-------------|:---------|:------------|--------:|
| 2001-01-01 | sr_ts_nobase | ews1     | credit      |   14.1  |
| 2001-01-01 | sr_ts_nobase | ews1     | usd         |   95.7  |
| 2001-01-01 | sr_ts_nobase | haar     | cpi_yoy     |   13    |
| 2001-01-01 | sr_ts_nobase | haar     | usd         |   14    |
| 2001-01-01 | sr_ts        | ews1     | usd         |  104    |
| 2001-01-01 | sr_ts        | ews2     | gpr,gold    |    8.18 |
| 2001-01-01 | sr_ts        | lag      | unrate      |   26    |
| 2001-01-01 | sr_ts        | vol      | cpi         |   26    |
| 2001-01-01 | sr_ts        | vol      | nfci        |   26    |
| 2001-01-01 | sr_switch    | ews1     | usd         |  104    |
| 2001-01-01 | sr_switch    | ews2     | claims,gold |   20.6  |
| 2001-01-01 | sr_switch    | haar     | cpi         |    5    |
| 2001-01-01 | sr_switch    | haar     | gold        |    4    |
| 2001-01-01 | sr_switch    | haar     | m2          |   18    |
| 2001-01-01 | sr_switch    | haar     | usd         |   20    |
| 2001-01-01 | sr_switch    | vol      | cpi         |   27    |
| 2001-01-01 | sr_switch    | vol      | usd         |   37    |
| 2006-01-01 | sr_ts        | haar     | usd         |   15    |
| 2006-01-01 | sr_switch    | ews1     | gold        |   83.6  |
| 2006-01-01 | sr_switch    | ews2     | cpi,gold    |   11.2  |
| 2006-01-01 | sr_switch    | ews2     | gs10,gold   |   24.3  |
| 2006-01-01 | sr_switch    | haar     | tb3         |    4    |
| 2006-01-01 | sr_switch    | vol      | gs10        |   17    |
| 2006-01-01 | sr_switch    | vol      | gs10        |   23    |
| 2006-01-01 | sr_switch    | vol      | indpro      |   30    |
| 2006-01-01 | sr_switch    | vol      | oil         |   22    |
| 2011-01-01 | sr_switch    | ews1     | usd         |  104    |
| 2011-01-01 | sr_switch    | haar     | cpi_yoy     |   13    |
| 2011-01-01 | sr_switch    | lag      | gpr         |    8    |
| 2011-01-01 | sr_switch    | vol      | indpro      |   27    |
| 2011-01-01 | sr_switch    | vol      | term        |   39    |
| 2011-01-01 | sr_switch    | vol      | usd         |   52    |
| 2016-01-01 | sr_ts_nobase | ews1     | indpro      |   78    |
| 2016-01-01 | sr_ts_nobase | ews2     | epu,gold    |   52    |
| 2016-01-01 | sr_ts_nobase | lag      | gs10        |   20    |
| 2016-01-01 | sr_ts        | ews1     | cpi         |    6.5  |
| 2016-01-01 | sr_ts        | ews2     | real3m,gold |   45.4  |
| 2016-01-01 | sr_ts        | lag      | gs10        |   25    |
| 2016-01-01 | sr_switch    | ews1     | oil         |   52    |
| 2016-01-01 | sr_switch    | ews2     | oil,gold    |   13    |
| 2016-01-01 | sr_switch    | lag      | cpi_yoy     |   17    |
| 2016-01-01 | sr_switch    | lag      | cpi_yoy     |   23    |
| 2016-01-01 | sr_switch    | lag      | gs10        |   20    |
| 2016-01-01 | sr_switch    | vol      | cpi         |   52    |
| 2016-01-01 | sr_switch    | vol      | indpro      |   28    |
| 2021-01-01 | sr_switch    | ews1     | unrate      |   80.2  |
| 2021-01-01 | sr_switch    | haar     | m2          |   17    |
| 2021-01-01 | sr_switch    | lag      | epu         |    4    |
| 2021-01-01 | sr_switch    | lag      | nfci        |   13    |
| 2021-01-01 | sr_switch    | lag      | term        |   24    |
| 2021-01-01 | sr_switch    | vol      | cpi_yoy     |   52    |
