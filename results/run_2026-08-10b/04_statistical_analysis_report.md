# Statistical Analysis Report — Full Run (320 generations)

Source: `results/run_2026-08-10b/03_full_results.csv`. Seed=42. Bootstrap resamples for median-diff CIs: 10000.

## Part 1: Setup & Data Checks

- Total rows: 320
- **Missing `readability_fit`: 3/320 (0.9%)** -- NOT zero, and this is expected: the pre-specified 100-word validity gate (readability formulas are unstable below this threshold, per Mani et al. 2021) excludes short outputs before scoring. Breakdown by config: {'C1_naive': 2, 'C2_retrieval_only': 1, 'C3_prompt_only': 0, 'C4_combined': 0}
- Missing `faithfulness`: 0/320 (0%, as expected -- faithfulness has no length-based exclusion).


### Normality (Shapiro-Wilk) on readability_fit, by config

| config            |   n |   shapiro_W |           p | normal_at_.05   |
|:------------------|----:|------------:|------------:|:----------------|
| C1_naive          |  78 |    0.946374 | 0.00250904  | False           |
| C2_retrieval_only |  79 |    0.94348  | 0.00161064  | False           |
| C3_prompt_only    |  80 |    0.924753 | 0.000160623 | False           |
| C4_combined       |  80 |    0.926014 | 0.000185069 | False           |


**Interpretation:** Not all configs pass Shapiro-Wilk at α=0.05 on the pooled (both-literacy) readability_fit distribution -- this is expected and has a specific known cause, not a general data-quality problem: within each config, readability_fit is bimodal, because high-literacy items cluster near one value and low-literacy items cluster near another (see Part 2.3/2.4). Pooling two well-separated clusters together produces a non-normal pooled distribution almost by construction. This justifies the non-parametric Friedman/Wilcoxon tests (Parts 2.1/2.2) as primary for config-only comparisons that ignore literacy. It does not by itself invalidate the mixed-effects model (Part 2.3), which models literacy explicitly rather than pooling over it -- but does mean that model's residuals, not the raw pooled values checked here, are the more relevant normality check for that model specifically (not re-verified separately here).


### Descriptive statistics by config

| config            |   n |   mean |   std |   median |
|:------------------|----:|-------:|------:|---------:|
| C1_naive          |  78 |  5.329 | 3.132 |    5.629 |
| C2_retrieval_only |  79 |  5.413 | 3.322 |    5.235 |
| C3_prompt_only    |  80 |  2.526 | 1.954 |    1.868 |
| C4_combined       |  80 |  2.396 | 1.914 |    1.961 |


### Descriptive statistics by config × literacy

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


## Part 2.1: Friedman Test (omnibus, all 4 configs)

H0: readability_fit distributions are equal across C1/C2/C3/C4.


**Friedman(χ²) = 9.476, df = 3, p = 0.02359** (n = 77 items with complete data across all 4 configs)


Medians by config: {'C1_naive': 5.661, 'C2_retrieval_only': 5.416, 'C3_prompt_only': 1.851, 'C4_combined': 1.723}


**Interpretation:** The omnibus test is significant at α=0.05 (p=0.02359). This test pools all items regardless of literacy level. The configs differ in pooled ranking even before splitting by literacy level; Part 2.3 and Part 2.4 decompose where that difference sits.


## Part 2.2: Wilcoxon Signed-Rank Pairwise Tests (Bonferroni-corrected)

6 pairwise comparisons, Bonferroni-adjusted α = 0.05/6 = 0.0083.


| comparison                          |   n |    W |     p_unc |   p_bonferroni | survives_bonferroni_.0083   |   rank_biserial_r |   cohens_d_z |   median_diff |   median_diff_ci95_lo |   median_diff_ci95_hi |
|:------------------------------------|----:|-----:|----------:|---------------:|:----------------------------|------------------:|-------------:|--------------:|----------------------:|----------------------:|
| C1_naive vs C2_retrieval_only       |  77 | 1255 | 0.2815    |      1         | False                       |           -0.1642 |      -0.1107 |       -0.2139 |               -0.4125 |                0.025  |
| C1_naive vs C3_prompt_only          |  78 |  692 | 2.377e-05 |      0.0001426 | True                        |            0.5508 |       0.6273 |        3.0338 |               -0.357  |                5.9469 |
| C1_naive vs C4_combined             |  78 |  657 | 1.08e-05  |      6.48e-05  | True                        |            0.5735 |       0.6666 |        4.1926 |                0.0434 |                6.1031 |
| C2_retrieval_only vs C3_prompt_only |  79 |  714 | 2.314e-05 |      0.0001388 | True                        |            0.5481 |       0.6212 |        4.2129 |               -0.4088 |                5.969  |
| C2_retrieval_only vs C4_combined    |  79 |  690 | 1.364e-05 |      8.187e-05 | True                        |            0.5633 |       0.6466 |        3.0697 |               -0.7181 |                6.2697 |
| C3_prompt_only vs C4_combined       |  80 | 1253 | 0.07837   |      0.4702    | False                       |            0.2265 |       0.1308 |        0.1495 |                0.0145 |                0.356  |


**Interpretation:** 4/6 comparisons survive the Bonferroni threshold. Effect sizes (rank-biserial r) are reported alongside p-values because p-values alone don't convey magnitude -- a comparison can be significant with a small effect, or vice versa with a small/unbalanced sample. Median-difference 95% CIs are bootstrap percentile intervals (10,000 resamples, seeded for reproducibility), not a parametric approximation.


## Part 2.3: Mixed-Effects Regression

**Model:** `readability_fit ~ C(config) * C(health_literacy) + (1 | item_id)`, REML.


```
                               Mixed Linear Model Regression Results
====================================================================================================
Model:                         MixedLM              Dependent Variable:              readability_fit
No. Observations:              317                  Method:                          REML           
No. Groups:                    80                   Scale:                           1.0818         
Min. group size:               3                    Log-Likelihood:                  -521.4626      
Max. group size:               4                    Converged:                       Yes            
Mean group size:               4.0                                                                  
----------------------------------------------------------------------------------------------------
                                                         Coef.  Std.Err.    z    P>|z| [0.025 0.975]
----------------------------------------------------------------------------------------------------
Intercept                                                 2.600    0.225  11.535 0.000  2.158  3.042
C(config)[T.C2_retrieval_only]                           -0.054    0.238  -0.227 0.820 -0.521  0.413
C(config)[T.C3_prompt_only]                               1.492    0.236   6.311 0.000  1.028  1.955
C(config)[T.C4_combined]                                  1.372    0.236   5.804 0.000  0.909  1.835
C(health_literacy)[T.low]                                 5.342    0.316  16.906 0.000  4.723  5.961
C(config)[T.C2_retrieval_only]:C(health_literacy)[T.low]  0.347    0.333   1.044 0.297 -0.305  1.000
C(config)[T.C3_prompt_only]:C(health_literacy)[T.low]    -8.474    0.332 -25.556 0.000 -9.124 -7.824
C(config)[T.C4_combined]:C(health_literacy)[T.low]       -8.495    0.332 -25.618 0.000 -9.144 -7.845
Group Var                                                 0.880    0.205                            
====================================================================================================

```


**R² marginal (fixed effects only): 0.785**
**R² conditional (fixed + random effects): 0.881**
(Nakagawa & Schielzeth 2013 R²_GLMM, computed manually -- statsmodels' MixedLM does not report this natively.)


### Incremental contribution of the interaction term

**Likelihood-ratio test** (ML fits, nested models): χ²(3) = 467.58, p = 5.054e-101. AIC 1051.6 with the interaction vs 1513.2 without.


This LRT replaces the partial η² previously used to size the interaction. Partial η² was computed from a between-groups two-way ANOVA that treated the four measurements of each item as independent observations (pseudo-replication), and partial η² values do not sum to the total variance explained, so reporting several side by side invites reading them as a variance budget.


| model | converged | R²_marginal | R²_conditional |
|---|---|---|---|
| `C(config) * C(health_literacy)` (with interaction) | True | 0.7848 | 0.8813 |
| `C(config) + C(health_literacy)` (additive) | True | 0.2672 | 0.2672 |


**The additive model is a singular fit and its R² must not be quoted.** Removing the interaction pushes the crossover into the residuals (residual variance 6.735 vs 1.082 for the interaction model) and drives the per-item random-effect variance to the zero boundary (3.639e-09), so its variance decomposition is not meaningful and the difference between the two marginal R² values is not a clean 'share of variance explained'. The degeneracy is itself the finding: an additive model cannot represent these data. Size the interaction with the likelihood-ratio test above, which compares the same two nested models without relying on the variance split.


### Residual normality check (mixed-effects model assumption)

- n residuals = 317
- Shapiro-Wilk W = 0.9950, p = 0.4019 → normal at α=.05: **True**
- mean = -0.0000, SD = 0.9242
- skew = 0.026, excess kurtosis = 0.283
- range = [-3.016, 2.551]


**Interpretation:** Part 1's Shapiro-Wilk tests the raw `readability_fit` distribution per config, which is a different assumption and does not license this model -- it is the *residuals* that are assumed approximately normal. The residuals do not depart significantly from normality at α=.05, so the model's inferential output can be read at face value.


**Interaction term(s) (`config:health_literacy`):**

- `C(config)[T.C2_retrieval_only]:C(health_literacy)[T.low]`: coef=0.347, SE=0.333, z=1.044, p=0.2966, 95% CI=[-0.305, 1.000]

- `C(config)[T.C3_prompt_only]:C(health_literacy)[T.low]`: coef=-8.474, SE=0.332, z=-25.556, p=4.656e-144, 95% CI=[-9.124, -7.824]

- `C(config)[T.C4_combined]:C(health_literacy)[T.low]`: coef=-8.495, SE=0.332, z=-25.618, p=9.526e-145, 95% CI=[-9.144, -7.845]


**Interpretation:** The config×literacy interaction is statistically significant for 2/3 interaction term(s) relative to the reference cell (significant: `C(config)[T.C3_prompt_only]:C(health_literacy)[T.low]`, `C(config)[T.C4_combined]:C(health_literacy)[T.low]`; not significant: `C(config)[T.C2_retrieval_only]:C(health_literacy)[T.low]`), meaning the effect of that config differs by literacy level rather than shifting both literacy groups by a common amount. This is the correctly-specified test for the interaction claim: it accounts for repeated measurement of the same item_id across configs, which a between-groups ANOVA would treat as independent observations. R²_marginal=0.785 indicates the fixed effects (config, literacy, and their interaction) alone explain 78% of the variance in readability_fit; the gap to R²_conditional (0.881) reflects item-to-item variability captured by the random intercept.


## Part 2.4: Post-hoc Contrasts (high- vs low-literacy within each config)

**Note on test choice:** high- and low-literacy rows within a config come from *different* items/personas (each persona has one fixed literacy level) -- this is an independent-samples comparison, not a paired one. We report Welch's t-test (unequal-variance, the safer default) and Mann-Whitney U (the correct non-parametric analogue for independent samples) side by side. We deliberately do NOT call this a 'Wilcoxon test' without qualification: the paired Wilcoxon *signed-rank* test used in Part 2.2 and the unpaired Mann-Whitney U (sometimes also called a 'Wilcoxon rank-sum test') are different tests with different assumptions, and conflating them is a common but real error.


Bonferroni-adjusted α = 0.05/4 = 0.0125.


| config            |   n_high |   n_low |   mean_high |   mean_low |   mean_diff_high_minus_low |   welch_t |   welch_p |   mannwhitney_U |   mannwhitney_p |   p_bonferroni | survives_bonferroni_.0125   |   cohens_d |   rank_biserial_r |   mean_diff_ci95_lo |   mean_diff_ci95_hi |
|:------------------|---------:|--------:|------------:|-----------:|---------------------------:|----------:|----------:|----------------:|----------------:|---------------:|:----------------------------|-----------:|------------------:|--------------------:|--------------------:|
| C1_naive          |       38 |      40 |      2.5781 |     7.9421 |                    -5.364  |  -14.8138 | 4.142e-24 |              18 |       1.239e-13 |      1.657e-23 | True                        |    -3.3501 |           -0.9763 |             -6.0852 |             -4.6428 |
| C2_retrieval_only |       39 |      40 |      2.5178 |     8.2355 |                    -5.7177 |  -15.218  | 8.387e-25 |              14 |       6.078e-14 |      3.355e-24 | True                        |    -3.4189 |           -0.9821 |             -6.466  |             -4.9694 |
| C3_prompt_only    |       40 |      40 |      4.0916 |     0.9596 |                     3.132  |   12.047  | 6.735e-17 |            1557 |       3.352e-13 |      2.694e-16 | True                        |     2.6938 |            0.9462 |              2.6107 |              3.6532 |
| C4_combined       |       40 |      40 |      3.9719 |     0.8194 |                     3.1525 |   13.0683 | 6.537e-19 |            1566 |       1.756e-13 |      2.615e-18 | True                        |     2.9222 |            0.9575 |              2.6696 |              3.6354 |


**Interpretation:** 4/4 configs show a significant high-vs-low readability_fit difference surviving Bonferroni correction. The gap does not merely differ in size across configs -- it **reverses direction**. In C3_prompt_only, C4_combined the high-literacy mean exceeds the low-literacy mean (positive mean_diff_high_minus_low), while in C1_naive, C2_retrieval_only the ordering flips (negative). Because readability_fit is a deviation-from-target measure where LOWER is better, this is the crossover the Part 2.3 interaction term is detecting: prompt conditioning moves the two literacy groups in opposite directions relative to their own targets, rather than shifting both by a common amount. Reporting only the magnitude of these gaps would obscure the sign change, which is the substantive finding.


## Part 3: Faithfulness (H2)


### Mean faithfulness by config (overall)

| config            |   n |   mean |    std |
|:------------------|----:|-------:|-------:|
| C1_naive          |  80 | 0.9753 | 0.0588 |
| C2_retrieval_only |  80 | 0.9742 | 0.0541 |
| C3_prompt_only    |  80 | 0.9689 | 0.062  |
| C4_combined       |  80 | 0.9646 | 0.0704 |


### Mean faithfulness by config × literacy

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


### Non-inferiority tests: is each config within 0.05 faithfulness of C1 (naive)?

H0 (inferior): (C1 − Cx) ≥ 0.05 · H1 (non-inferior): (C1 − Cx) < 0.05. Declared non-inferior when the one-sided 95% CI upper bound on (C1 − Cx) falls below the margin.


| comparison | C1 mean | Cx mean | mean diff (C1−Cx) | one-sided 95% CI upper | non-inferior at 0.05 |
|---|---|---|---|---|---|

| C1 vs C2_retrieval_only | 0.9753 | 0.9742 | +0.0011 | 0.0159 | **True** |

| C1 vs C3_prompt_only | 0.9753 | 0.9689 | +0.0064 | 0.0222 | **True** |

| C1 vs C4_combined | 0.9753 | 0.9646 | +0.0106 | 0.0276 | **True** |


**Interpretation:** All 3 configurations are declared non-inferior to the naive baseline at the 0.05 margin. The largest absolute faithfulness difference from C1 is 0.0106 (C4_combined), against per-config SDs of order 0.061 -- an order of magnitude smaller than the within-config spread. Differences of this size should not be described as a faithfulness trade-off between configurations.


#### Detail: C2 (retrieval-only) vs C1

H0 (inferior): (C1 − C2) ≥ 0.05 · H1 (non-inferior): (C1 − C2) < 0.05

- C1 mean = 0.9753, C2 mean = 0.9742
- Mean diff (C1 − C2) = 0.0011
- Two-sided Welch t-test (for reference): t = 0.120, p = 0.9044
- **One-sided 95% CI upper bound on (C1 − C2): 0.0159**
- **Non-inferior at margin=0.05: True**


**Interpretation:** The one-sided upper bound (0.0159) is below the pre-specified 0.05 margin, so retrieval conditioning is declared non-inferior to the naive baseline on faithfulness at this margin. Per the original analysis plan: a non-significant two-sided test is not by itself proof of equivalence -- the one-sided bound-vs-margin comparison above is the actual non-inferiority claim; the two-sided test is reported only for reference/comparability.
