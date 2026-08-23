# Appendix D: Statistical Results
**Generated file — do not edit by hand.** Produced by `scripts/04_analyse.py` from `results/run_2026-08-10b/03_full_results.csv` on 2026-08-10 (RUN_ID=2026-08-10b, seed=42). Any edit will be overwritten on the next run; interpretation belongs in the Results chapter, not here.

N = 320 generations. readability_fit missing: 3 (100-word validity gate); faithfulness missing: 0.

## Table D.1 — Shapiro-Wilk normality of readability_fit by configuration
| config            |   n |   shapiro_W |         p | normal_at_.05   |
|:------------------|----:|------------:|----------:|:----------------|
| C1_naive          |  78 |      0.9464 | 0.002509  | False           |
| C2_retrieval_only |  79 |      0.9435 | 0.001611  | False           |
| C3_prompt_only    |  80 |      0.9248 | 0.0001606 | False           |
| C4_combined       |  80 |      0.926  | 0.0001851 | False           |

## Table D.2 — Descriptive statistics for readability_fit by configuration
| config            |   n |   mean |   std |   median |
|:------------------|----:|-------:|------:|---------:|
| C1_naive          |  78 |  5.329 | 3.132 |    5.629 |
| C2_retrieval_only |  79 |  5.413 | 3.322 |    5.235 |
| C3_prompt_only    |  80 |  2.526 | 1.954 |    1.868 |
| C4_combined       |  80 |  2.396 | 1.914 |    1.961 |

## Table D.3 — Descriptive statistics for readability_fit by configuration × literacy
|                               |   n |   mean |   std |   median |
|:------------------------------|----:|-------:|------:|---------:|
| ('C1_naive', 'high')          |  38 |  2.578 | 1.546 |    2.632 |
| ('C1_naive', 'low')           |  40 |  7.942 | 1.651 |    8.122 |
| ('C2_retrieval_only', 'high') |  39 |  2.518 | 1.559 |    2.167 |
| ('C2_retrieval_only', 'low')  |  40 |  8.235 | 1.776 |    8.148 |
| ('C3_prompt_only', 'high')    |  40 |  4.092 | 1.503 |    4.095 |
| ('C3_prompt_only', 'low')     |  40 |  0.96  | 0.666 |    0.865 |
| ('C4_combined', 'high')       |  40 |  3.972 | 1.36  |    3.72  |
| ('C4_combined', 'low')        |  40 |  0.819 | 0.691 |    0.725 |

## Table D.4 — Friedman omnibus test across configurations
| statistic | df | p | n complete items |
|---|---|---|---|
| 9.4759 | 3 | 0.02359 | 77 |

Medians by configuration: {'C1_naive': 5.661, 'C2_retrieval_only': 5.416, 'C3_prompt_only': 1.851, 'C4_combined': 1.723}

## Table D.5 — Wilcoxon signed-rank pairwise comparisons (Bonferroni-corrected)
| comparison                          |   n |    W |     p_unc |   p_bonferroni | survives_bonferroni_.0083   |   rank_biserial_r |   cohens_d_z |   median_diff |   median_diff_ci95_lo |   median_diff_ci95_hi |
|:------------------------------------|----:|-----:|----------:|---------------:|:----------------------------|------------------:|-------------:|--------------:|----------------------:|----------------------:|
| C1_naive vs C2_retrieval_only       |  77 | 1255 | 0.2815    |      1         | False                       |           -0.1642 |      -0.1107 |       -0.2139 |               -0.4125 |                0.025  |
| C1_naive vs C3_prompt_only          |  78 |  692 | 2.377e-05 |      0.0001426 | True                        |            0.5508 |       0.6273 |        3.0338 |               -0.357  |                5.9469 |
| C1_naive vs C4_combined             |  78 |  657 | 1.08e-05  |      6.48e-05  | True                        |            0.5735 |       0.6666 |        4.1926 |                0.0434 |                6.1031 |
| C2_retrieval_only vs C3_prompt_only |  79 |  714 | 2.314e-05 |      0.0001388 | True                        |            0.5481 |       0.6212 |        4.2129 |               -0.4088 |                5.969  |
| C2_retrieval_only vs C4_combined    |  79 |  690 | 1.364e-05 |      8.187e-05 | True                        |            0.5633 |       0.6466 |        3.0697 |               -0.7181 |                6.2697 |
| C3_prompt_only vs C4_combined       |  80 | 1253 | 0.07837   |      0.4702    | False                       |            0.2265 |       0.1308 |        0.1495 |                0.0145 |                0.356  |

## Table D.6 — Mixed-effects model coefficients
Model: `readability_fit ~ C(config) * C(health_literacy)`, random intercept per `item_id`, REML.

| term                                                     |    coef |     SE |        z |          p |   ci95_lo |   ci95_hi |
|:---------------------------------------------------------|--------:|-------:|---------:|-----------:|----------:|----------:|
| Intercept                                                |  2.6001 | 0.2254 |  11.5355 | 8.739e-31  |    2.1583 |    3.0419 |
| C(config)[T.C2_retrieval_only]                           | -0.0541 | 0.2382 |  -0.2273 | 0.8202     |   -0.521  |    0.4127 |
| C(config)[T.C3_prompt_only]                              |  1.4915 | 0.2363 |   6.311  | 2.772e-10  |    1.0283 |    1.9547 |
| C(config)[T.C4_combined]                                 |  1.3718 | 0.2363 |   5.8044 | 6.459e-09  |    0.9086 |    1.835  |
| C(health_literacy)[T.low]                                |  5.3421 | 0.316  |  16.906  | 4.064e-64  |    4.7227 |    5.9614 |
| C(config)[T.C2_retrieval_only]:C(health_literacy)[T.low] |  0.3475 | 0.3329 |   1.0438 | 0.2966     |   -0.305  |    1      |
| C(config)[T.C3_prompt_only]:C(health_literacy)[T.low]    | -8.474  | 0.3316 | -25.5564 | 4.656e-144 |   -9.1239 |   -7.8241 |
| C(config)[T.C4_combined]:C(health_literacy)[T.low]       | -8.4946 | 0.3316 | -25.6184 | 9.526e-145 |   -9.1444 |   -7.8447 |
| Group Var                                                |  0.8133 | 0.1974 |   4.1211 | 3.771e-05  |    0.4265 |    1.2001 |

## Table D.7 — Interaction term: likelihood-ratio test and variance explained
| test | value |
|---|---|
| LRT χ² (ML, nested) | 467.58 |
| df | 3 |
| p | 5.054e-101 |
| AIC with interaction | 1051.6 |
| AIC additive | 1513.2 |

| model | converged | singular | R²_marginal | R²_conditional |
|---|---|---|---|---|
| with interaction | True | False | 0.7848 | 0.8813 |
| additive (no interaction) | True | True | 0.2672 | 0.2672 |

The additive model is a singular fit (per-item random-effect variance 3.639e-09, residual variance 6.735); its R² is reported for completeness only and is not a valid basis for a variance-share claim. Use the LRT above.

## Table D.8 — Mixed-model residual normality
| n | Shapiro-Wilk W | p | normal at α=.05 | mean | SD | skew | excess kurtosis | min | max |
|---|---|---|---|---|---|---|---|---|---|
| 317 | 0.9950 | 0.4019 | True | -0.0000 | 0.9242 | 0.026 | 0.283 | -3.016 | 2.551 |

## Table D.9 — Post-hoc high- vs low-literacy contrasts within each configuration
| config            |   n_high |   n_low |   mean_high |   mean_low |   mean_diff_high_minus_low |   welch_t |   welch_p |   mannwhitney_U |   mannwhitney_p |   p_bonferroni | survives_bonferroni_.0125   |   cohens_d |   rank_biserial_r |   mean_diff_ci95_lo |   mean_diff_ci95_hi |
|:------------------|---------:|--------:|------------:|-----------:|---------------------------:|----------:|----------:|----------------:|----------------:|---------------:|:----------------------------|-----------:|------------------:|--------------------:|--------------------:|
| C1_naive          |       38 |      40 |      2.5781 |     7.9421 |                    -5.364  |  -14.8138 | 4.142e-24 |              18 |       1.239e-13 |      1.657e-23 | True                        |    -3.3501 |           -0.9763 |             -6.0852 |             -4.6428 |
| C2_retrieval_only |       39 |      40 |      2.5178 |     8.2355 |                    -5.7177 |  -15.218  | 8.387e-25 |              14 |       6.078e-14 |      3.355e-24 | True                        |    -3.4189 |           -0.9821 |             -6.466  |             -4.9694 |
| C3_prompt_only    |       40 |      40 |      4.0916 |     0.9596 |                     3.132  |   12.047  | 6.735e-17 |            1557 |       3.352e-13 |      2.694e-16 | True                        |     2.6938 |            0.9462 |              2.6107 |              3.6532 |
| C4_combined       |       40 |      40 |      3.9719 |     0.8194 |                     3.1525 |   13.0683 | 6.537e-19 |            1566 |       1.756e-13 |      2.615e-18 | True                        |     2.9222 |            0.9575 |              2.6696 |              3.6354 |

## Table D.10 — Faithfulness by configuration
| config            |   n |   mean |    std |
|:------------------|----:|-------:|-------:|
| C1_naive          |  80 | 0.9753 | 0.0588 |
| C2_retrieval_only |  80 | 0.9742 | 0.0541 |
| C3_prompt_only    |  80 | 0.9689 | 0.062  |
| C4_combined       |  80 | 0.9646 | 0.0704 |

## Table D.11 — Faithfulness by configuration × literacy
|                               |   n |   mean |    std |
|:------------------------------|----:|-------:|-------:|
| ('C1_naive', 'high')          |  40 | 0.9868 | 0.0444 |
| ('C1_naive', 'low')           |  40 | 0.9638 | 0.0691 |
| ('C2_retrieval_only', 'high') |  40 | 0.9662 | 0.0645 |
| ('C2_retrieval_only', 'low')  |  40 | 0.9821 | 0.0405 |
| ('C3_prompt_only', 'high')    |  40 | 0.9738 | 0.0545 |
| ('C3_prompt_only', 'low')     |  40 | 0.9641 | 0.0691 |
| ('C4_combined', 'high')       |  40 | 0.9669 | 0.078  |
| ('C4_combined', 'low')        |  40 | 0.9624 | 0.0628 |

## Table D.12 — One-sided non-inferiority tests against C1 (naive), margin 0.05
| comparison | C1 mean | Cx mean | mean diff (C1−Cx) | one-sided 95% CI upper | non-inferior |
|---|---|---|---|---|---|
| C1 vs C2_retrieval_only | 0.9753 | 0.9742 | +0.0011 | 0.0159 | True |
| C1 vs C3_prompt_only | 0.9753 | 0.9689 | +0.0064 | 0.0222 | True |
| C1 vs C4_combined | 0.9753 | 0.9646 | +0.0106 | 0.0276 | True |
