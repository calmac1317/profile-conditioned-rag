# Human Reviewer Agreement Report

Items sampled and scored by the reviewer: 48 of 48 (48 with a Medical_Accuracy_Score, 48 with a Clarity_Score).

Analyses pairing reviewer scores with automated metrics use fewer items where the automated value is missing: `readability_fit` is undefined for outputs below the 100-word scoring threshold. Correlation with `readability_fit` therefore uses n = 47; correlation with `faithfulness` uses n = 48; the kappa analysis, which needs both, uses n = 47.

## Descriptive statistics

| Dimension | Mean | SD | Min | Max | n |
|---|---|---|---|---|---|
| Medical_Accuracy_Score | 8.15 | 0.58 | 6 | 9 | 48 |
| Clarity_Score | 7.58 | 0.92 | 5 | 9 | 48 |

## Spearman correlations

- Clarity_Score vs `readability_fit`: rho = -0.427, p = 0.0028, n = 47 (moderate negative correlation)
- Medical_Accuracy_Score vs `faithfulness`: rho = 0.127, p = 0.3893, n = 48 (weak positive correlation)

## Cohen's kappa (binary acceptability, threshold >= 6/10)

- Human acceptable: Medical_Accuracy_Score >= 6 AND Clarity_Score >= 6 (97.9% of items)
- Automated acceptable: `hit` (readability target met) AND `faithfulness` >= 0.7 (21.3% of items)
- kappa = 0.012, n = 47 (slight agreement)
- Raw percentage agreement = 23.4% (11/47 items)

### Marginal distributions and the 2x2 table

| | Automated: acceptable | Automated: not acceptable | Row total |
|---|---|---|---|
| Human: acceptable | 10 | 36 | 46 |
| Human: not acceptable | 0 | 1 | 1 |
| Column total | 10 | 37 | 47 |

Reviewer marginal: 97.9% acceptable. Automated marginal: 21.3% acceptable. Reviewer score SDs: Medical_Accuracy_Score 0.58, Clarity_Score 0.92.

## Interpretation

- **Clarity vs `readability_fit` (rho = -0.427, p = 0.0028): the expected direction.** `readability_fit` is a deviation-from-target measure on which LOWER is better, while Clarity_Score is a quality rating on which HIGHER is better. A negative correlation is therefore agreement, not disagreement: outputs the reviewer rated as clearer sat closer to their persona's target reading grade. The magnitude falls in the 'moderate' band, so the automated readability measure tracks the reviewer's judgement of clarity but does not substitute for it.
- **Medical accuracy vs `faithfulness` (rho = 0.127, p = 0.3893).** These measure different things and the weak association is expected rather than surprising: faithfulness asks whether claims are supported by the retrieved passage, while the reviewer judged whether the content is medically correct. An output can be faithful to a passage that is itself outdated, and can be medically sound while drawing on knowledge beyond the retrieved context. Faithfulness should not be reported as a proxy for clinical accuracy.
- **Kappa (0.012) must be read against the marginals, not on its own.** Raw agreement is 23.4%, but the reviewer judged 97.9% of items acceptable while the automated criterion judged 21.3% acceptable. When marginals are this skewed in opposite directions, kappa is driven toward zero almost regardless of observed agreement -- the well-documented kappa paradox. The low value here reflects the strictness of the automated acceptability rule (`hit` requires the output to land within one grade of target, which most outputs miss) rather than a reviewer who disagrees with the automated metrics. The two criteria are not measuring the same construct at the same threshold, and the correlation results above are the more informative comparison.

*No RAGAS-named column exists in the pipeline output; `faithfulness` (a RAGAS-style faithfulness score already computed in `full_results.csv`) is used as the automated Medical Accuracy proxy. Update `FAITHFULNESS_ACCEPTABLE_THRESHOLD` in this script if the dissertation's methodology chapter specifies a different cutoff.*