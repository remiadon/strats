# Gold 3m forward log return: weekly kernels, momentum base, symbolic switching regression

- 469 monthly samples (1987-07-01 to 2026-07-01), weekly grid of 2135 Fridays, 19 channels, 213 initial terminals
- GP: {'population_size': 800, 'generations': 30, 'max_complexity': 15, 'seeds': (0, 1, 2, 3)}; EM: {'population_size': 400, 'generations': 20, 'max_complexity': 7, 'seeds': (0, 1, 2, 3)}, 3 iterations, gate max complexity 5, expert parsimony 0.01, recurrence True
- OOS: 2001-01-01 onwards, 307 months, always-long hit rate 0.642

## Out-of-sample metrics (pooled)

| model        |   R2_oos_vs_mean |   R2_oos_vs_zero |     IC |   hit_rate |   signed_ret_ann |
|:-------------|-----------------:|-----------------:|-------:|-----------:|-----------------:|
| hist_mean    |            0     |            0     | -0.137 |      0.557 |            0.051 |
| momentum     |           -0.006 |           -0.005 | -0.082 |      0.531 |            0.033 |
| sr_ts_nobase |           -0.099 |           -0.099 | -0.143 |      0.537 |            0.03  |
| sr_ts        |           -0.1   |           -0.1   | -0.192 |      0.596 |            0.074 |
| sr_switch    |           -0.128 |           -0.127 | -0.019 |      0.564 |            0.049 |

## OOS R² vs training mean, per test block

| model        |   2001-01-01 |   2006-01-01 |   2011-01-01 |   2016-01-01 |   2021-01-01 |
|:-------------|-------------:|-------------:|-------------:|-------------:|-------------:|
| hist_mean    |        0     |        0     |        0     |        0     |        0     |
| momentum     |       -0.084 |        0.011 |        0.022 |       -0.022 |        0.013 |
| sr_ts_nobase |       -0.024 |       -0.085 |       -0.533 |        0.07  |        0.06  |
| sr_ts        |        0.315 |       -0.028 |       -0.894 |        0.045 |        0.058 |
| sr_switch    |        0.287 |       -0.176 |       -0.289 |       -0.462 |       -0.051 |

## Selected models

| fold       | model        | expr                                                                                                                                                                                                                                                                     |   complexity |   train_r2 |   val_r2 |
|:-----------|:-------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------:|-----------:|---------:|
| 2001-01-01 | sr_ts_nobase | haar__usd__17                                                                                                                                                                                                                                                            |            2 |      0.15  |   -0.098 |
| 2001-01-01 | sr_ts        | ews2__cpi__gold__13 + ews2__usd__gold__26 - haar__usd__17 + lag__gs10__2                                                                                                                                                                                                 |            9 |      0.377 |   -1.173 |
| 2001-01-01 | sr_switch    | Piecewise((-0.07807*ews1__gs10__99.2 + 0.135*mom + 0.07807*vol__cpi__24 - 0.07807*vol__gold__23 + 0.1201, haar__usd__17 > 1.421), (-0.03903*ews1__usd__2.1*lag__cpi_yoy__26*vol__tb3__10 - 0.08445*mom + 0.07007, True))                                                 |          nan |    nan     |   -0.802 |
| 2006-01-01 | sr_ts_nobase | gpr + haar__usd__17                                                                                                                                                                                                                                                      |            4 |      0.119 |    0.285 |
| 2006-01-01 | sr_ts        | gpr*haar__usd__18                                                                                                                                                                                                                                                        |            4 |      0.12  |    0.267 |
| 2006-01-01 | sr_switch    | Piecewise((0.03777*ews1__gpr__9.75*haar__tb3__10*vol__usd__52 - 0.1381*mom - 0.09944, vol__cpi_yoy__13 > 1.205), (-0.1217*ews1__gold__7.21*ews1__m2__1.77*ews1__oil__12.7 + 0.3788*mom + 0.2934, True))                                                                  |          nan |    nan     |   -0.304 |
| 2011-01-01 | sr_ts_nobase | pdiv(lag__tb3__10, haar__usd__19*lag__gpr__8*vol__cpi_yoy__13)                                                                                                                                                                                                           |           10 |      0.258 |    0.221 |
| 2011-01-01 | sr_ts        | -ews1__indpro__104*haar__gold__5*lag__cpi_yoy__26*lag__gs10__2*pdiv(-1, vol__cpi__26)                                                                                                                                                                                    |           12 |      0.288 |    0.235 |
| 2011-01-01 | sr_switch    | Piecewise((-0.04285*mom - 0.09338*pdiv(cpi_yoy, ews1__gpr__34.2*vol__usd__52) + 0.09978, vol__cpi_yoy__13 > 1.206), (-0.1476*ews2__cpi__gold__17.3 - 0.1476*ews2__gold__epu__9.35 - 0.1476*haar__oil__9 + 0.3417*mom + 0.6103, True))                                    |          nan |    nan     |   -0.3   |
| 2016-01-01 | sr_ts_nobase | -pdiv(gs10, gpr*vol__cpi_yoy__14)                                                                                                                                                                                                                                        |            6 |      0.204 |   -0.611 |
| 2016-01-01 | sr_ts        | pdiv(-gs10, ews2__gold__mcap_gdp__18.4*lag__gpr__6*vol__real3m__13)                                                                                                                                                                                                      |            9 |      0.249 |   -0.752 |
| 2016-01-01 | sr_switch    | Piecewise((-0.1373*ews2__gold__epu__7.9*ews2__gpr__gold__17.3*ews2__m2__gold__8.78 + 0.2199*mom + 0.419, pdiv(ews1__indpro__76.8, ews1__oil__104) > 1.181), (-0.05278*ews1__term__34.6 - 0.05278*lag__cpi_yoy__26 - 0.009945*mom + 0.05278*vol__epu__38 + 0.1037, True)) |          nan |    nan     |   -0.993 |
| 2021-01-01 | sr_ts_nobase | gpr                                                                                                                                                                                                                                                                      |            1 |      0.044 |   -0.006 |
| 2021-01-01 | sr_ts        | gpr                                                                                                                                                                                                                                                                      |            1 |      0.038 |   -0.015 |
| 2021-01-01 | sr_switch    | Piecewise((0.06187*gpr*haar__nfci__8*vol__real3m__46 - 0.004319*mom - 0.1103, ews2__gold__nasdaq__17.3 > 1.6), (0.138*lag__gpr__4 - 0.1361*mom + 0.138*vol__cpi_yoy__9 - 0.138*vol__unrate__13 - 0.1716, True))                                                          |          nan |    nan     |   -0.03  |

## Learnt kernel parameters in the selected models

| fold       | model        | kernel   | channels      |   param |
|:-----------|:-------------|:---------|:--------------|--------:|
| 2001-01-01 | sr_ts_nobase | haar     | usd           |   17    |
| 2001-01-01 | sr_ts        | ews2     | cpi,gold      |   13    |
| 2001-01-01 | sr_ts        | ews2     | usd,gold      |   26    |
| 2001-01-01 | sr_ts        | haar     | usd           |   17    |
| 2001-01-01 | sr_ts        | lag      | gs10          |    2    |
| 2001-01-01 | sr_switch    | ews1     | gs10          |   99.2  |
| 2001-01-01 | sr_switch    | ews1     | usd           |    2.1  |
| 2001-01-01 | sr_switch    | haar     | usd           |   17    |
| 2001-01-01 | sr_switch    | lag      | cpi_yoy       |   26    |
| 2001-01-01 | sr_switch    | vol      | cpi           |   24    |
| 2001-01-01 | sr_switch    | vol      | gold          |   23    |
| 2001-01-01 | sr_switch    | vol      | tb3           |   10    |
| 2006-01-01 | sr_ts_nobase | haar     | usd           |   17    |
| 2006-01-01 | sr_ts        | haar     | usd           |   18    |
| 2006-01-01 | sr_switch    | ews1     | gold          |    7.21 |
| 2006-01-01 | sr_switch    | ews1     | gpr           |    9.75 |
| 2006-01-01 | sr_switch    | ews1     | m2            |    1.77 |
| 2006-01-01 | sr_switch    | ews1     | oil           |   12.7  |
| 2006-01-01 | sr_switch    | haar     | tb3           |   10    |
| 2006-01-01 | sr_switch    | vol      | cpi_yoy       |   13    |
| 2006-01-01 | sr_switch    | vol      | usd           |   52    |
| 2011-01-01 | sr_ts_nobase | haar     | usd           |   19    |
| 2011-01-01 | sr_ts_nobase | lag      | gpr           |    8    |
| 2011-01-01 | sr_ts_nobase | lag      | tb3           |   10    |
| 2011-01-01 | sr_ts_nobase | vol      | cpi_yoy       |   13    |
| 2011-01-01 | sr_ts        | ews1     | indpro        |  104    |
| 2011-01-01 | sr_ts        | haar     | gold          |    5    |
| 2011-01-01 | sr_ts        | lag      | cpi_yoy       |   26    |
| 2011-01-01 | sr_ts        | lag      | gs10          |    2    |
| 2011-01-01 | sr_ts        | vol      | cpi           |   26    |
| 2011-01-01 | sr_switch    | ews1     | gpr           |   34.2  |
| 2011-01-01 | sr_switch    | ews2     | cpi,gold      |   17.3  |
| 2011-01-01 | sr_switch    | ews2     | gold,epu      |    9.35 |
| 2011-01-01 | sr_switch    | haar     | oil           |    9    |
| 2011-01-01 | sr_switch    | vol      | cpi_yoy       |   13    |
| 2011-01-01 | sr_switch    | vol      | usd           |   52    |
| 2016-01-01 | sr_ts_nobase | vol      | cpi_yoy       |   14    |
| 2016-01-01 | sr_ts        | ews2     | gold,mcap_gdp |   18.4  |
| 2016-01-01 | sr_ts        | lag      | gpr           |    6    |
| 2016-01-01 | sr_ts        | vol      | real3m        |   13    |
| 2016-01-01 | sr_switch    | ews1     | indpro        |   76.8  |
| 2016-01-01 | sr_switch    | ews1     | oil           |  104    |
| 2016-01-01 | sr_switch    | ews1     | term          |   34.6  |
| 2016-01-01 | sr_switch    | ews2     | gold,epu      |    7.9  |
| 2016-01-01 | sr_switch    | ews2     | gpr,gold      |   17.3  |
| 2016-01-01 | sr_switch    | ews2     | m2,gold       |    8.78 |
| 2016-01-01 | sr_switch    | lag      | cpi_yoy       |   26    |
| 2016-01-01 | sr_switch    | vol      | epu           |   38    |
| 2021-01-01 | sr_switch    | ews2     | gold,nasdaq   |   17.3  |
| 2021-01-01 | sr_switch    | haar     | nfci          |    8    |
| 2021-01-01 | sr_switch    | lag      | gpr           |    4    |
| 2021-01-01 | sr_switch    | vol      | cpi_yoy       |    9    |
| 2021-01-01 | sr_switch    | vol      | real3m        |   46    |
| 2021-01-01 | sr_switch    | vol      | unrate        |   13    |
