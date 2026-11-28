# Gold 3m forward log return: weekly kernels, momentum base, symbolic switching regression

- 469 monthly samples (1987-07-01 to 2026-07-01), weekly grid of 2135 Fridays, 19 channels, 213 initial terminals
- GP: {'population_size': 800, 'generations': 30, 'max_complexity': 15, 'seeds': (0, 1, 2, 3)}; EM: {'population_size': 400, 'generations': 20, 'max_complexity': 12, 'seeds': (0, 1, 2, 3)}, 3 iterations
- OOS: 2001-01-01 onwards, 307 months, always-long hit rate 0.642

## Out-of-sample metrics (pooled)

| model        |   R2_oos_vs_mean |   R2_oos_vs_zero |     IC |   hit_rate |   signed_ret_ann |
|:-------------|-----------------:|-----------------:|-------:|-----------:|-----------------:|
| hist_mean    |            0     |            0     | -0.137 |      0.557 |            0.051 |
| momentum     |           -0.006 |           -0.005 | -0.082 |      0.531 |            0.033 |
| sr_ts        |           -0.101 |           -0.101 | -0.06  |      0.557 |            0.052 |
| sr_switch    |           -0.237 |           -0.236 | -0.08  |      0.524 |            0.015 |
| sr_ts_nobase |           -0.328 |           -0.328 | -0.168 |      0.537 |            0.035 |

## OOS R² vs training mean, per test block

| model        |   2001-01-01 |   2006-01-01 |   2011-01-01 |   2016-01-01 |   2021-01-01 |
|:-------------|-------------:|-------------:|-------------:|-------------:|-------------:|
| hist_mean    |        0     |        0     |        0     |        0     |        0     |
| momentum     |       -0.084 |        0.011 |        0.022 |       -0.022 |        0.013 |
| sr_ts        |        0.201 |       -0.083 |       -0.787 |        0.028 |        0.114 |
| sr_switch    |       -0.17  |       -0.228 |       -0.359 |       -0.298 |       -0.17  |
| sr_ts_nobase |       -0.029 |       -0.7   |       -0.891 |        0.032 |        0.09  |

## Selected models

| fold       | model        | expr                                                                                                                                                                                                                                                                                                                                                                                                      |   complexity |   train_r2 |   val_r2 |
|:-----------|:-------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------:|-----------:|---------:|
| 2001-01-01 | sr_ts_nobase | haar__usd__18                                                                                                                                                                                                                                                                                                                                                                                             |            2 |      0.152 |   -0.095 |
| 2001-01-01 | sr_ts        | -ews1__gold__10.7*gs10                                                                                                                                                                                                                                                                                                                                                                                    |            3 |      0.17  |   -0.751 |
| 2001-01-01 | sr_switch    | Piecewise((-0.05069*ews1__gold__78 - 0.05069*haar__gs10__4 - 0.05069*haar__real3m__26 - 0.05069*haar__unrate__23 - 0.05069*haar__usd__10 + 0.08632*mom + 0.3661, pdiv(ews1__gold__3.08 - haar__usd__15, vol__unrate__17) < -0.03814), (-0.09884*lag__cpi_yoy__26 - 0.1109*mom - 0.09884*pdiv(ews1__nfci__5.32, vol__cpi_yoy__13) + 0.2244, True))                                                         |          nan |    nan     |   -1.477 |
| 2006-01-01 | sr_ts_nobase | ews1__epu__52 + haar__real3m__18 + tb3 + vol__indpro__40                                                                                                                                                                                                                                                                                                                                                  |            8 |      0.169 |    0.331 |
| 2006-01-01 | sr_ts        | credit*gpr*pdiv(haar__usd__17, ews1__usd__1*ews2__gold__unrate__7.3*haar__gold__5*vol__term__39)                                                                                                                                                                                                                                                                                                          |           15 |      0.367 |    0.297 |
| 2006-01-01 | sr_switch    | Piecewise((0.03341*ews1__gpr__14.2*ews1__tb3__6.26*vol__usd__52*pdiv(ews2__gold__usd__8.32, ews1__epu__32.7) - 0.09694*mom - 0.08152, vol__cpi_yoy__13 > 1.205), (-0.1494*ews1__gold__5.53*ews1__oil__10.2 - 0.1494*ews2__gold__epu__23 - 0.1494*ews2__gpr__gold__6.5 - 0.1494*haar__m2__3 + 0.3089*mom + 0.9516, True))                                                                                  |          nan |    nan     |   -0.144 |
| 2011-01-01 | sr_ts_nobase | -gpr*haar__usd__17 + gs10                                                                                                                                                                                                                                                                                                                                                                                 |            5 |      0.234 |    0.179 |
| 2011-01-01 | sr_ts        | -ews1__indpro__78*lag__gs10__26                                                                                                                                                                                                                                                                                                                                                                           |            4 |      0.199 |    0.193 |
| 2011-01-01 | sr_switch    | Piecewise((0.02128*ews1__gpr__26 + 0.02128*ews1__real3m__34.8 + 0.02128*ews2__gold__usd__26*lag__credit__26 - 0.01841*mom + 0.02128*vol__usd__36 - 0.1111, vol__cpi_yoy__13 > 1.209), (0.1546*ews2__gold__nasdaq__17.3 + 0.1546*ews2__mcap_gdp__gold__12.3 - 0.008587*mom + 0.1546*vol__cpi_yoy__10 + 0.1546*pdiv(ews2__term__gold__34.6, lag__nfci__26) - 0.8183, True))                                 |          nan |    nan     |   -1.023 |
| 2016-01-01 | sr_ts_nobase | pdiv(gs10, ews2__gold__mcap_gdp__22.7*gpr*vol__real3m__13)                                                                                                                                                                                                                                                                                                                                                |            8 |      0.235 |   -0.517 |
| 2016-01-01 | sr_ts        | gpr - gs10 + vol__cpi_yoy__52                                                                                                                                                                                                                                                                                                                                                                             |            5 |      0.218 |   -0.668 |
| 2016-01-01 | sr_switch    | Piecewise((0.1866*mom + 1.209*pdiv(ews2__mcap_gdp__gold__6.5, ews1__gold__4.31*ews2__gold__epu__6.68*ews2__gpr__gold__17) - 0.5591, ews1__indpro__76.7**6*haar__tb3__26*vol__gs10__52 > 49.31), (0.06474*mom - 0.4429*pdiv(ews2__gold__cpi__13, ews1__tb3__19.4*mcap_gdp*vol__term__13 + vol__indpro__52) + 0.1784, True))                                                                                |          nan |    nan     |   -1.839 |
| 2021-01-01 | sr_ts_nobase | ews2__gold__nasdaq__26 + gpr + haar__nfci__9 + vol__cpi_yoy__13                                                                                                                                                                                                                                                                                                                                           |            8 |      0.18  |    0.033 |
| 2021-01-01 | sr_ts        | ews2__gold__mcap_gdp__17.3 + gpr + vol__cpi_yoy__10                                                                                                                                                                                                                                                                                                                                                       |            6 |      0.144 |   -0.008 |
| 2021-01-01 | sr_switch    | Piecewise((-0.1405*ews1__gs10__2.66 - 0.1405*ews1__mcap_gdp__104 - 0.1405*ews2__gold__usd__9.75 - 0.1405*ews2__term__gold__52 - 0.1405*lag__cpi_yoy__26 + 0.06148*mom + 1.108, ews2__gold__nasdaq__18.9 + ews2__gold__nasdaq__23 + vol__mcap_gdp__7 + vol__real3m__8 > 5.545), (0.05937*haar__credit__4*haar__nasdaq__26*lag__gpr__4*pdiv(vol__cpi_yoy__9, vol__unrate__15) - 0.0908*mom - 0.1636, True)) |          nan |    nan     |   -0.216 |

## Learnt kernel parameters in the selected models

| fold       | model        | kernel   | channels      |   param |
|:-----------|:-------------|:---------|:--------------|--------:|
| 2001-01-01 | sr_ts_nobase | haar     | usd           |   18    |
| 2001-01-01 | sr_ts        | ews1     | gold          |   10.7  |
| 2001-01-01 | sr_switch    | ews1     | gold          |    3.08 |
| 2001-01-01 | sr_switch    | ews1     | gold          |   78    |
| 2001-01-01 | sr_switch    | ews1     | nfci          |    5.32 |
| 2001-01-01 | sr_switch    | haar     | gs10          |    4    |
| 2001-01-01 | sr_switch    | haar     | real3m        |   26    |
| 2001-01-01 | sr_switch    | haar     | unrate        |   23    |
| 2001-01-01 | sr_switch    | haar     | usd           |   10    |
| 2001-01-01 | sr_switch    | haar     | usd           |   15    |
| 2001-01-01 | sr_switch    | lag      | cpi_yoy       |   26    |
| 2001-01-01 | sr_switch    | vol      | cpi_yoy       |   13    |
| 2001-01-01 | sr_switch    | vol      | unrate        |   17    |
| 2006-01-01 | sr_ts_nobase | ews1     | epu           |   52    |
| 2006-01-01 | sr_ts_nobase | haar     | real3m        |   18    |
| 2006-01-01 | sr_ts_nobase | vol      | indpro        |   40    |
| 2006-01-01 | sr_ts        | ews1     | usd           |    1    |
| 2006-01-01 | sr_ts        | ews2     | gold,unrate   |    7.3  |
| 2006-01-01 | sr_ts        | haar     | gold          |    5    |
| 2006-01-01 | sr_ts        | haar     | usd           |   17    |
| 2006-01-01 | sr_ts        | vol      | term          |   39    |
| 2006-01-01 | sr_switch    | ews1     | epu           |   32.7  |
| 2006-01-01 | sr_switch    | ews1     | gold          |    5.53 |
| 2006-01-01 | sr_switch    | ews1     | gpr           |   14.2  |
| 2006-01-01 | sr_switch    | ews1     | oil           |   10.2  |
| 2006-01-01 | sr_switch    | ews1     | tb3           |    6.26 |
| 2006-01-01 | sr_switch    | ews2     | gold,epu      |   23    |
| 2006-01-01 | sr_switch    | ews2     | gold,usd      |    8.32 |
| 2006-01-01 | sr_switch    | ews2     | gpr,gold      |    6.5  |
| 2006-01-01 | sr_switch    | haar     | m2            |    3    |
| 2006-01-01 | sr_switch    | vol      | cpi_yoy       |   13    |
| 2006-01-01 | sr_switch    | vol      | usd           |   52    |
| 2011-01-01 | sr_ts_nobase | haar     | usd           |   17    |
| 2011-01-01 | sr_ts        | ews1     | indpro        |   78    |
| 2011-01-01 | sr_ts        | lag      | gs10          |   26    |
| 2011-01-01 | sr_switch    | ews1     | gpr           |   26    |
| 2011-01-01 | sr_switch    | ews1     | real3m        |   34.8  |
| 2011-01-01 | sr_switch    | ews2     | gold,nasdaq   |   17.3  |
| 2011-01-01 | sr_switch    | ews2     | gold,usd      |   26    |
| 2011-01-01 | sr_switch    | ews2     | mcap_gdp,gold |   12.3  |
| 2011-01-01 | sr_switch    | ews2     | term,gold     |   34.6  |
| 2011-01-01 | sr_switch    | lag      | credit        |   26    |
| 2011-01-01 | sr_switch    | lag      | nfci          |   26    |
| 2011-01-01 | sr_switch    | vol      | cpi_yoy       |   10    |
| 2011-01-01 | sr_switch    | vol      | cpi_yoy       |   13    |
| 2011-01-01 | sr_switch    | vol      | usd           |   36    |
| 2016-01-01 | sr_ts_nobase | ews2     | gold,mcap_gdp |   22.7  |
| 2016-01-01 | sr_ts_nobase | vol      | real3m        |   13    |
| 2016-01-01 | sr_ts        | vol      | cpi_yoy       |   52    |
| 2016-01-01 | sr_switch    | ews1     | gold          |    4.31 |
| 2016-01-01 | sr_switch    | ews1     | indpro        |   76.7  |
| 2016-01-01 | sr_switch    | ews1     | tb3           |   19.4  |
| 2016-01-01 | sr_switch    | ews2     | gold,cpi      |   13    |
| 2016-01-01 | sr_switch    | ews2     | gold,epu      |    6.68 |
| 2016-01-01 | sr_switch    | ews2     | gpr,gold      |   17    |
| 2016-01-01 | sr_switch    | ews2     | mcap_gdp,gold |    6.5  |
| 2016-01-01 | sr_switch    | haar     | tb3           |   26    |
| 2016-01-01 | sr_switch    | vol      | gs10          |   52    |
| 2016-01-01 | sr_switch    | vol      | indpro        |   52    |
| 2016-01-01 | sr_switch    | vol      | term          |   13    |
| 2021-01-01 | sr_ts_nobase | ews2     | gold,nasdaq   |   26    |
| 2021-01-01 | sr_ts_nobase | haar     | nfci          |    9    |
| 2021-01-01 | sr_ts_nobase | vol      | cpi_yoy       |   13    |
| 2021-01-01 | sr_ts        | ews2     | gold,mcap_gdp |   17.3  |
| 2021-01-01 | sr_ts        | vol      | cpi_yoy       |   10    |
| 2021-01-01 | sr_switch    | ews1     | gs10          |    2.66 |
| 2021-01-01 | sr_switch    | ews1     | mcap_gdp      |  104    |
| 2021-01-01 | sr_switch    | ews2     | gold,nasdaq   |   18.9  |
| 2021-01-01 | sr_switch    | ews2     | gold,nasdaq   |   23    |
| 2021-01-01 | sr_switch    | ews2     | gold,usd      |    9.75 |
| 2021-01-01 | sr_switch    | ews2     | term,gold     |   52    |
| 2021-01-01 | sr_switch    | haar     | credit        |    4    |
| 2021-01-01 | sr_switch    | haar     | nasdaq        |   26    |
| 2021-01-01 | sr_switch    | lag      | cpi_yoy       |   26    |
| 2021-01-01 | sr_switch    | lag      | gpr           |    4    |
| 2021-01-01 | sr_switch    | vol      | cpi_yoy       |    9    |
| 2021-01-01 | sr_switch    | vol      | mcap_gdp      |    7    |
| 2021-01-01 | sr_switch    | vol      | real3m        |    8    |
| 2021-01-01 | sr_switch    | vol      | unrate        |   15    |
