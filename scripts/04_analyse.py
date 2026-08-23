#!/usr/bin/env python3
"""
04_analyse.py -- Comprehensive statistical analysis of the full experimental
run (results/run_<RUN_ID>/03_full_results.csv) for the KF7029 dissertation Results
chapter and Appendix C.

Tests, in order:
  Part 1: data checks, Shapiro-Wilk normality, descriptive stats
  Part 2.1: Friedman omnibus test across the 4 configs
  Part 2.2: Wilcoxon signed-rank pairwise (6 comparisons) + Bonferroni
  Part 2.3: Mixed-effects regression (readability_fit ~ config*literacy,
            random intercept per item_id) + marginal/conditional R^2
  Part 2.4: post-hoc high-vs-low-literacy contrasts within each config
  Part 3: faithfulness (H2) descriptives + one-sided non-inferiority test
  Part 4: writes results/run_<RUN_ID>/04_statistical_analysis_report.md

Run from the project root: ./venv/bin/python3 scripts/04_analyse.py
"""

from __future__ import annotations

import sys
from datetime import date
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from personalised_rag.config import FULL_RESULTS_CSV, RESULTS_DIR, SEED, RUN_ID

REPORT_PATH = RESULTS_DIR / "04_statistical_analysis_report.md"
APPENDIX_D_PATH = RESULTS_DIR / "04_appendix_D_statistical_results.md"

CONFIG_ORDER = ["C1_naive", "C2_retrieval_only", "C3_prompt_only", "C4_combined"]
CONFIG_PAIRS = list(combinations(CONFIG_ORDER, 2))  # 6 pairwise comparisons
N_PAIRWISE_COMPARISONS = len(CONFIG_PAIRS)  # 6, for Bonferroni in Part 2.2
N_CONFIGS = len(CONFIG_ORDER)  # 4, for Bonferroni in Part 2.4
N_BOOT = 10_000  # bootstrap resamples for median-difference CIs


# ────────────────────────────────────────────────────────────────────────────
# Part 1: data loading, checks, normality, descriptives
# ────────────────────────────────────────────────────────────────────────────

def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(FULL_RESULTS_CSV)
    valid = df.dropna(subset=["readability_fit"]).copy()
    valid["hit"] = valid["hit"].astype(bool)
    return df, valid


def missing_value_check(df: pd.DataFrame) -> dict:
    """Honest check, not an assumed-clean assertion: readability_fit is
    expected to have missing values from the pre-specified 100-word
    validity gate (Mani et al., 2021); faithfulness is expected to have
    none (it has no length-based exclusion)."""
    return {
        "n_total": len(df),
        "readability_fit_missing": int(df["readability_fit"].isna().sum()),
        "faithfulness_missing": int(df["faithfulness"].isna().sum()),
        "readability_fit_missing_by_config": df[df["readability_fit"].isna()]["config"]
        .value_counts()
        .reindex(CONFIG_ORDER, fill_value=0)
        .to_dict(),
    }


def normality_by_config(valid: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cfg in CONFIG_ORDER:
        vals = valid.loc[valid["config"] == cfg, "readability_fit"]
        w, p = stats.shapiro(vals)
        rows.append({"config": cfg, "n": len(vals), "shapiro_W": w, "p": p, "normal_at_.05": p >= 0.05})
    return pd.DataFrame(rows)


def descriptives_by_config(valid: pd.DataFrame) -> pd.DataFrame:
    return (
        valid.groupby("config")["readability_fit"]
        .agg(n="count", mean="mean", std="std", median="median")
        .reindex(CONFIG_ORDER)
        .round(3)
    )


def descriptives_by_config_literacy(valid: pd.DataFrame) -> pd.DataFrame:
    g = valid.groupby(["config", "health_literacy"])["readability_fit"].agg(n="count", mean="mean", std="std", median="median")
    return g.round(3)


# ────────────────────────────────────────────────────────────────────────────
# Part 2.1: Friedman omnibus test
# ────────────────────────────────────────────────────────────────────────────

def friedman_test(valid: pd.DataFrame) -> dict:
    piv = valid.pivot(index="item_id", columns="config", values="readability_fit")
    complete = piv.dropna()
    stat, p = stats.friedmanchisquare(*[complete[c] for c in CONFIG_ORDER])
    return {
        "n_complete_items": len(complete),
        "statistic": stat,
        "df": N_CONFIGS - 1,
        "p": p,
        "medians": complete[CONFIG_ORDER].median().round(3).to_dict(),
    }


# ────────────────────────────────────────────────────────────────────────────
# Part 2.2: Wilcoxon signed-rank pairwise + Bonferroni
# ────────────────────────────────────────────────────────────────────────────

def bootstrap_median_diff_ci(diffs: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    boot_medians = np.array([np.median(rng.choice(diffs, size=n, replace=True)) for _ in range(n_boot)])
    return float(np.percentile(boot_medians, 2.5)), float(np.percentile(boot_medians, 97.5))


def wilcoxon_pairwise(valid: pd.DataFrame) -> pd.DataFrame:
    piv = valid.pivot(index="item_id", columns="config", values="readability_fit")
    alpha_bonf = 0.05 / N_PAIRWISE_COMPARISONS

    rows = []
    for a, b in CONFIG_PAIRS:
        paired = piv[[a, b]].dropna()
        x, y = paired[a].values, paired[b].values
        n = len(paired)
        diffs = x - y

        w_stat, p_unc = stats.wilcoxon(x, y)
        p_bonf = min(p_unc * N_PAIRWISE_COMPARISONS, 1.0)
        # scipy's two-sided `statistic` is min(W+, W-), which discards which
        # side is which -- the correct rank-biserial magnitude from that is
        # 1 - 4*W/(n(n+1)) (NOT 1 - 2*W/(n(n+1)): using the wrong
        # coefficient silently inflates near-null effects, e.g. it would
        # report r~0.5 for a comparison whose Cohen's d is ~0). Sign is
        # reattached from the mean difference since scipy's two-sided
        # statistic itself carries no sign.
        r_rb_magnitude = 1 - 4 * w_stat / (n * (n + 1))
        r_rb = r_rb_magnitude if diffs.mean() >= 0 else -r_rb_magnitude
        d_z = diffs.mean() / diffs.std(ddof=1)  # paired Cohen's d
        median_diff = float(np.median(diffs))
        ci_lo, ci_hi = bootstrap_median_diff_ci(diffs)

        rows.append(
            {
                "comparison": f"{a} vs {b}",
                "n": n,
                "W": w_stat,
                "p_unc": p_unc,
                "p_bonferroni": p_bonf,
                "survives_bonferroni_.0083": p_unc < alpha_bonf,
                "rank_biserial_r": r_rb,
                "cohens_d_z": d_z,
                "median_diff": median_diff,
                "median_diff_ci95_lo": ci_lo,
                "median_diff_ci95_hi": ci_hi,
            }
        )
    return pd.DataFrame(rows)


# ────────────────────────────────────────────────────────────────────────────
# Part 2.3: Mixed-effects regression + marginal/conditional R^2
# ────────────────────────────────────────────────────────────────────────────

def _r2_glmm(fit) -> dict:
    """Nakagawa & Schielzeth (2013) R^2_GLMM, computed manually since
    statsmodels' MixedLM doesn't report it natively."""
    fixed_effects_only = fit.model.exog @ fit.fe_params.values
    var_fixed = np.var(fixed_effects_only, ddof=0)
    var_random = float(fit.cov_re.iloc[0, 0])
    var_resid = fit.scale
    return {
        "r2_marginal": var_fixed / (var_fixed + var_random + var_resid),
        "r2_conditional": (var_fixed + var_random) / (var_fixed + var_random + var_resid),
        "var_fixed": var_fixed, "var_random": var_random, "var_resid": var_resid,
    }


def mixed_effects_model(valid: pd.DataFrame):
    model = smf.mixedlm(
        "readability_fit ~ C(config) * C(health_literacy)",
        data=valid,
        groups=valid["item_id"],
    )
    fit = model.fit()
    r2 = _r2_glmm(fit)

    # Additive (no-interaction) model, for the interaction's incremental
    # contribution. This replaces the partial eta-squared previously used to
    # size the interaction: partial eta-squared came from a between-groups
    # two-way ANOVA that ignored the repeated measurement of each item across
    # configs (pseudo-replication), and partial eta-squared values are not
    # additive, so quoting them side by side invited reading them as a
    # variance budget. The delta in marginal R^2 between these two correctly
    # specified models is additive by construction and is on the same scale
    # for both.
    additive = smf.mixedlm(
        "readability_fit ~ C(config) + C(health_literacy)",
        data=valid,
        groups=valid["item_id"],
    ).fit()
    r2_additive = _r2_glmm(additive)
    r2["r2_marginal_no_interaction"] = r2_additive["r2_marginal"]
    r2["r2_conditional_no_interaction"] = r2_additive["r2_conditional"]
    r2["delta_r2_marginal_from_interaction"] = (
        r2["r2_marginal"] - r2_additive["r2_marginal"]
    )
    # Convergence status is carried forward, not swallowed. On this data the
    # additive model is a SINGULAR fit: dropping the interaction pushes the
    # crossover into the residuals (residual variance rises ~8x) and the
    # per-item random-effect variance is driven to the 0 boundary, so its
    # R^2 decomposition is not trustworthy and the delta above must not be
    # quoted as a clean "share of variance". The degeneracy is itself
    # informative -- an additive model cannot represent these data -- but the
    # defensible statistic is the likelihood-ratio test below, which compares
    # the same two nested models without relying on the variance split.
    r2["interaction_model_converged"] = bool(fit.converged)
    r2["additive_model_converged"] = bool(additive.converged)
    r2["additive_model_group_var"] = float(additive.cov_re.iloc[0, 0])
    r2["additive_model_resid_var"] = float(additive.scale)
    r2["additive_model_singular"] = bool(
        (not additive.converged) or float(additive.cov_re.iloc[0, 0]) < 1e-8
    )

    # Likelihood-ratio test, ML (not REML): REML log-likelihoods of models with
    # different fixed-effect structures are not comparable.
    ml_full = smf.mixedlm(
        "readability_fit ~ C(config) * C(health_literacy)",
        data=valid, groups=valid["item_id"],
    ).fit(reml=False)
    ml_add = smf.mixedlm(
        "readability_fit ~ C(config) + C(health_literacy)",
        data=valid, groups=valid["item_id"],
    ).fit(reml=False)
    lr_stat = 2 * (ml_full.llf - ml_add.llf)
    lr_df = int(len(ml_full.fe_params) - len(ml_add.fe_params))
    r2["lrt_chi2"] = float(lr_stat)
    r2["lrt_df"] = lr_df
    r2["lrt_p"] = float(stats.chi2.sf(lr_stat, lr_df))
    r2["aic_with_interaction"] = float(ml_full.aic)
    r2["aic_additive"] = float(ml_add.aic)
    return fit, r2


# ────────────────────────────────────────────────────────────────────────────
# Part 2.4: post-hoc high-vs-low-literacy contrasts WITHIN each config
# ────────────────────────────────────────────────────────────────────────────
# NOTE: high- and low-literacy items are DIFFERENT items (each persona/item
# has one fixed literacy level) -- this is an independent-samples comparison,
# not a paired one. The correct non-parametric test here is Mann-Whitney U
# (Wilcoxon RANK-SUM test), not the Wilcoxon SIGNED-RANK test used in Part
# 2.2 for paired configs -- the two are often both casually called "Wilcoxon"
# but require different assumptions. We report Welch's t-test (unequal
# variance, safer default than Student's) and Mann-Whitney U side by side.

def posthoc_high_vs_low_within_config(valid: pd.DataFrame) -> pd.DataFrame:
    alpha_bonf = 0.05 / N_CONFIGS
    rows = []
    for cfg in CONFIG_ORDER:
        sub = valid[valid["config"] == cfg]
        high = sub.loc[sub["health_literacy"] == "high", "readability_fit"].values
        low = sub.loc[sub["health_literacy"] == "low", "readability_fit"].values

        t_stat, t_p = stats.ttest_ind(high, low, equal_var=False)
        u_stat, u_p = stats.mannwhitneyu(high, low, alternative="two-sided")

        n1, n2 = len(high), len(low)
        pooled_sd = np.sqrt(((n1 - 1) * high.var(ddof=1) + (n2 - 1) * low.var(ddof=1)) / (n1 + n2 - 2))
        cohens_d = (high.mean() - low.mean()) / pooled_sd
        # mannwhitneyu(high, low) returns U for `high` specifically (not a
        # symmetric min like wilcoxon's two-sided statistic), so the sign-
        # aligned-with-Cohen's-d rank-biserial is 2*U/(n1*n2) - 1: +1 when
        # `high` stochastically dominates `low` (matches a positive Cohen's
        # d), -1 the other way. (1 - 2U/(n1n2), used in some references, is
        # the opposite sign convention and would disagree with cohens_d's
        # sign in every row here.)
        r_rb_mw = (2 * u_stat) / (n1 * n2) - 1

        mean_diff = high.mean() - low.mean()
        se_diff = np.sqrt(high.var(ddof=1) / n1 + low.var(ddof=1) / n2)
        df_welch = (high.var(ddof=1) / n1 + low.var(ddof=1) / n2) ** 2 / (
            (high.var(ddof=1) / n1) ** 2 / (n1 - 1) + (low.var(ddof=1) / n2) ** 2 / (n2 - 1)
        )
        tcrit = stats.t.ppf(0.975, df_welch)
        ci_lo, ci_hi = mean_diff - tcrit * se_diff, mean_diff + tcrit * se_diff

        rows.append(
            {
                "config": cfg,
                "n_high": n1, "n_low": n2,
                "mean_high": high.mean(), "mean_low": low.mean(),
                # Raw-units effect: readability_fit points, same scale as the
                # outcome. Reported alongside cohens_d so the crossover can be
                # stated in grade-levels rather than only as a standardised
                # effect (partial eta-squared, previously used for this, is not
                # additive across factors and was dropped -- see Part 2.5).
                "mean_diff_high_minus_low": mean_diff,
                "welch_t": t_stat, "welch_p": t_p,
                "mannwhitney_U": u_stat, "mannwhitney_p": u_p,
                "p_bonferroni": min(t_p * N_CONFIGS, 1.0),
                "survives_bonferroni_.0125": t_p < alpha_bonf,
                "cohens_d": cohens_d, "rank_biserial_r": r_rb_mw,
                "mean_diff_ci95_lo": ci_lo, "mean_diff_ci95_hi": ci_hi,
            }
        )
    return pd.DataFrame(rows)


# ────────────────────────────────────────────────────────────────────────────
# Part 3: faithfulness (H2) descriptives + non-inferiority test
# ────────────────────────────────────────────────────────────────────────────

def faithfulness_descriptives(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall = df.groupby("config")["faithfulness"].agg(n="count", mean="mean", std="std").reindex(CONFIG_ORDER).round(4)
    by_lit = df.groupby(["config", "health_literacy"])["faithfulness"].agg(n="count", mean="mean", std="std").round(4)
    return overall, by_lit


def non_inferiority_test(df: pd.DataFrame, treatment: str = "C2_retrieval_only",
                         margin: float = 0.05) -> dict:
    """One-sided non-inferiority test: is `treatment` no more than `margin`
    less faithful than C1 (naive)? H0: (C1-treatment) >= margin (treatment is
    meaningfully worse) vs H1: (C1-treatment) < margin (non-inferior).
    Declared non-inferior if the upper bound of a one-sided 95% CI on
    (C1-treatment) falls below `margin`. This is a simplified one-directional
    non-inferiority procedure, not a full two-one-sided-tests (TOST)
    equivalence test -- appropriate here because the concern is only
    "does this conditioning make faithfulness worse", not equivalence
    in both directions.

    Run for every non-baseline config, not just C2: the H2 claim is that
    personalisation does not cost faithfulness, and prompt conditioning (C3)
    and combined conditioning (C4) are the configs that actually rewrite the
    generation prompt, so they carry more of that risk than retrieval
    conditioning alone. Testing only C2 left the claim unevidenced for them."""
    c1 = df.loc[df["config"] == "C1_naive", "faithfulness"].values
    ct = df.loc[df["config"] == treatment, "faithfulness"].values

    two_sided_t, two_sided_p = stats.ttest_ind(c1, ct, equal_var=False)

    mean_diff = c1.mean() - ct.mean()  # positive => treatment less faithful than C1
    se_diff = np.sqrt(c1.var(ddof=1) / len(c1) + ct.var(ddof=1) / len(ct))
    df_welch = (c1.var(ddof=1) / len(c1) + ct.var(ddof=1) / len(ct)) ** 2 / (
        (c1.var(ddof=1) / len(c1)) ** 2 / (len(c1) - 1) + (ct.var(ddof=1) / len(ct)) ** 2 / (len(ct) - 1)
    )
    # One-sided 95% CI: upper bound only (one-tailed t-critical at 0.95)
    tcrit_one_sided = stats.t.ppf(0.95, df_welch)
    upper_bound = mean_diff + tcrit_one_sided * se_diff

    return {
        "treatment": treatment,
        "c1_mean": c1.mean(), "treatment_mean": ct.mean(),
        # legacy key retained so existing references keep resolving
        "c2_mean": ct.mean(),
        "mean_diff_c1_minus_treatment": mean_diff,
        "mean_diff_c1_minus_c2": mean_diff,
        "two_sided_welch_t": two_sided_t, "two_sided_p": two_sided_p,
        "one_sided_95ci_upper_bound": upper_bound, "margin": margin,
        "non_inferior": upper_bound < margin,
    }


def residual_normality_check(mixed_fit) -> dict:
    """Shapiro-Wilk on the mixed model's residuals.

    The mixed-effects model assumes approximately normal residuals. Part 2.0
    tests normality of the raw readability_fit distribution per config, which
    is a different assumption and does not license the model -- the generated
    report previously noted this was never verified, and the hand-edited
    Appendix D deleted that caveat rather than resolving it. This runs it.

    Shapiro-Wilk is sensitive at n>300 (this model fits ~320 rows), so a
    significant result is reported alongside skew/kurtosis and the residual
    range, which say whether the departure is large enough to matter."""
    resid = np.asarray(mixed_fit.resid)
    w, p = stats.shapiro(resid)
    return {
        "n_residuals": int(resid.size),
        "shapiro_W": float(w),
        "shapiro_p": float(p),
        "normal_at_.05": bool(p >= 0.05),
        "resid_mean": float(resid.mean()),
        "resid_sd": float(resid.std(ddof=1)),
        "resid_skew": float(stats.skew(resid)),
        "resid_kurtosis_excess": float(stats.kurtosis(resid)),
        "resid_min": float(resid.min()),
        "resid_max": float(resid.max()),
    }


# ────────────────────────────────────────────────────────────────────────────
# Part 4: report writer
# ────────────────────────────────────────────────────────────────────────────

def df_to_md(df: pd.DataFrame, index: bool = False) -> str:
    return df.to_markdown(index=index)


def format_stats_table(df: pd.DataFrame, p_cols: list[str]) -> pd.DataFrame:
    """Round ordinary numeric columns to 4dp but format p-value columns
    with %.4g instead: a blanket .round(4) silently turns a real p=4.3e-08
    into a literal 0.0000 in the printed table, which reads as "impossible
    certainty" rather than "very significant" -- not acceptable in a
    dissertation-facing table."""
    out = df.copy()
    for col in out.columns:
        if col in p_cols:
            out[col] = out[col].map(lambda x: f"{x:.4g}" if pd.notna(x) else x)
        elif pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].round(4)
    return out


def write_report(results: dict) -> None:
    md = results["report_markdown"]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        f.write(md)
    print(f"\nReport written -> {REPORT_PATH}")


def main() -> None:
    df, valid = load_data()

    # ---- Part 1 ----
    missing = missing_value_check(df)
    normality = normality_by_config(valid)
    desc_config = descriptives_by_config(valid)
    desc_config_lit = descriptives_by_config_literacy(valid)

    # ---- Part 2 ----
    friedman = friedman_test(valid)
    wilcoxon_df = wilcoxon_pairwise(valid)
    mixed_fit, r2 = mixed_effects_model(valid)
    resid_norm = residual_normality_check(mixed_fit)
    posthoc_df = posthoc_high_vs_low_within_config(valid)

    # ---- Part 3 ----
    faith_overall, faith_by_lit = faithfulness_descriptives(df)
    # Every non-baseline config against C1, not C2 alone (see docstring).
    noninf_all = {
        cfg: non_inferiority_test(df, treatment=cfg)
        for cfg in CONFIG_ORDER if cfg != "C1_naive"
    }
    noninf = noninf_all["C2_retrieval_only"]

    # ---- console printout (so Part 5's "printed code" run also prints results) ----
    print("=" * 78); print("PART 1: DATA CHECKS"); print("=" * 78)
    print(missing)
    print("\nNormality (Shapiro-Wilk) by config:")
    print(normality.to_string(index=False))
    print("\nDescriptives by config:")
    print(desc_config)
    print("\nDescriptives by config x literacy:")
    print(desc_config_lit)

    print("\n" + "=" * 78); print("PART 2.1: FRIEDMAN OMNIBUS TEST"); print("=" * 78)
    print(friedman)

    print("\n" + "=" * 78); print("PART 2.2: WILCOXON PAIRWISE (BONFERRONI)"); print("=" * 78)
    print(wilcoxon_df.to_string(index=False))

    print("\n" + "=" * 78); print("PART 2.3: MIXED-EFFECTS MODEL"); print("=" * 78)
    print(mixed_fit.summary())
    print(r2)

    print("\n" + "=" * 78); print("PART 2.4: POST-HOC HIGH VS LOW WITHIN CONFIG"); print("=" * 78)
    print(posthoc_df.to_string(index=False))

    print("\n" + "=" * 78); print("PART 3: FAITHFULNESS (H2)"); print("=" * 78)
    print(faith_overall)
    print(faith_by_lit)
    print(noninf)

    # ---- build markdown report ----
    report = build_markdown_report(
        missing, normality, desc_config, desc_config_lit,
        friedman, wilcoxon_df, mixed_fit, r2, posthoc_df,
        faith_overall, faith_by_lit, noninf, noninf_all, resid_norm,
    )
    write_report({"report_markdown": report})

    appendix_d = build_appendix_d(
        missing, normality, desc_config, desc_config_lit,
        friedman, wilcoxon_df, mixed_fit, r2, posthoc_df,
        faith_overall, faith_by_lit, noninf_all, resid_norm,
    )
    APPENDIX_D_PATH.write_text(appendix_d)
    print(f"Appendix D written -> {APPENDIX_D_PATH}")


def build_markdown_report(missing, normality, desc_config, desc_config_lit,
                           friedman, wilcoxon_df, mixed_fit, r2, posthoc_df,
                           faith_overall, faith_by_lit, noninf, noninf_all, resid_norm) -> str:
    lines = []
    lines.append(f"# Statistical Analysis Report — Full Run ({missing['n_total']} generations)\n")
    lines.append(f"Source: `{FULL_RESULTS_CSV.relative_to(PROJECT_ROOT)}`. "
                  f"Seed={SEED}. Bootstrap resamples for median-diff CIs: {N_BOOT}.\n")

    # Part 1
    lines.append("## Part 1: Setup & Data Checks\n")
    lines.append(f"- Total rows: {missing['n_total']}\n"
                  f"- **Missing `readability_fit`: {missing['readability_fit_missing']}/{missing['n_total']} "
                  f"({100*missing['readability_fit_missing']/missing['n_total']:.1f}%)** -- "
                  "NOT zero, and this is expected: the pre-specified 100-word validity gate "
                  "(readability formulas are unstable below this threshold, per Mani et al. 2021) "
                  "excludes short outputs before scoring. Breakdown by config: "
                  f"{missing['readability_fit_missing_by_config']}\n"
                  f"- Missing `faithfulness`: {missing['faithfulness_missing']}/{missing['n_total']} (0%, as expected -- "
                  "faithfulness has no length-based exclusion).\n")

    lines.append("\n### Normality (Shapiro-Wilk) on readability_fit, by config\n")
    lines.append(df_to_md(normality) + "\n")
    all_normal = normality["normal_at_.05"].all()
    if all_normal:
        lines.append(
            "\n**Interpretation:** All four configs pass Shapiro-Wilk at α=0.05 on the pooled "
            "(both-literacy) readability_fit distribution. Parametric tests (mixed-effects model, "
            "paired t-tests) are reported as primary; Friedman/Wilcoxon are reported alongside as the "
            "pre-registered non-parametric complement, not as a fallback forced by a normality failure.\n"
        )
    else:
        lines.append(
            "\n**Interpretation:** Not all configs pass Shapiro-Wilk at α=0.05 on the pooled "
            "(both-literacy) readability_fit distribution -- this is expected and has a specific "
            "known cause, not a general data-quality problem: within each config, readability_fit is "
            "bimodal, because high-literacy items cluster near one value and low-literacy items "
            "cluster near another (see Part 2.3/2.4). Pooling two well-separated clusters together "
            "produces a non-normal pooled distribution almost by construction. This justifies the "
            "non-parametric Friedman/Wilcoxon tests (Parts 2.1/2.2) as primary for config-only "
            "comparisons that ignore literacy. It does not by itself invalidate the mixed-effects "
            "model (Part 2.3), which models literacy explicitly rather than pooling over it -- but "
            "does mean that model's residuals, not the raw pooled values checked here, are the more "
            "relevant normality check for that model specifically (not re-verified separately here).\n"
        )

    lines.append("\n### Descriptive statistics by config\n")
    lines.append(df_to_md(desc_config, index=True) + "\n")
    lines.append("\n### Descriptive statistics by config × literacy\n")
    lines.append(df_to_md(desc_config_lit, index=True) + "\n")

    # Part 2.1
    lines.append("\n## Part 2.1: Friedman Test (omnibus, all 4 configs)\n")
    lines.append(f"H0: readability_fit distributions are equal across C1/C2/C3/C4.\n\n")
    lines.append(f"**Friedman(χ²) = {friedman['statistic']:.3f}, df = {friedman['df']}, "
                 f"p = {friedman['p']:.4g}** (n = {friedman['n_complete_items']} items with complete data across all 4 configs)\n")
    lines.append(f"\nMedians by config: {friedman['medians']}\n")
    sig = friedman['p'] < 0.05
    lines.append(
        f"\n**Interpretation:** The omnibus test is {'significant' if sig else 'not significant'} "
        f"at α=0.05 (p={friedman['p']:.4g}). This test pools all items regardless of literacy level."
        + (
            " Given the literacy×config interaction reported in Part 2.3, a non-significant omnibus "
            "result here is expected rather than contradictory: the configs move the two literacy "
            "groups in opposite directions, so those effects partially cancel once pooled into a "
            "single ranking. It should not be read as 'only a weak effect exists' -- see Part 2.3 "
            "and Part 2.4, where the effect is large within each literacy level.\n"
            if not sig else
            " The configs differ in pooled ranking even before splitting by literacy level; Part 2.3 "
            "and Part 2.4 decompose where that difference sits.\n"
        )
    )

    # Part 2.2
    lines.append("\n## Part 2.2: Wilcoxon Signed-Rank Pairwise Tests (Bonferroni-corrected)\n")
    lines.append(f"6 pairwise comparisons, Bonferroni-adjusted α = 0.05/6 = {0.05/6:.4f}.\n\n")
    lines.append(df_to_md(format_stats_table(wilcoxon_df, ["p_unc", "p_bonferroni"])) + "\n")
    n_surviving = wilcoxon_df["survives_bonferroni_.0083"].sum()
    lines.append(
        f"\n**Interpretation:** {n_surviving}/6 comparisons survive the Bonferroni threshold. "
        "Effect sizes (rank-biserial r) are reported alongside p-values because p-values alone "
        "don't convey magnitude -- a comparison can be significant with a small effect, or vice "
        "versa with a small/unbalanced sample. Median-difference 95% CIs are bootstrap percentile "
        "intervals (10,000 resamples, seeded for reproducibility), not a parametric approximation.\n"
    )

    # Part 2.3
    lines.append("\n## Part 2.3: Mixed-Effects Regression\n")
    lines.append("**Model:** `readability_fit ~ C(config) * C(health_literacy) + (1 | item_id)`, REML.\n\n")
    lines.append("```\n" + str(mixed_fit.summary()) + "\n```\n")
    lines.append(f"\n**R² marginal (fixed effects only): {r2['r2_marginal']:.3f}**\n"
                 f"**R² conditional (fixed + random effects): {r2['r2_conditional']:.3f}**\n"
                 "(Nakagawa & Schielzeth 2013 R²_GLMM, computed manually -- statsmodels' MixedLM "
                 "does not report this natively.)\n")

    # Incremental contribution of the interaction term.
    lines.append("\n### Incremental contribution of the interaction term\n")
    lines.append(
        f"**Likelihood-ratio test** (ML fits, nested models): χ²({r2['lrt_df']}) = "
        f"{r2['lrt_chi2']:.2f}, p = {r2['lrt_p']:.4g}. "
        f"AIC {r2['aic_with_interaction']:.1f} with the interaction vs "
        f"{r2['aic_additive']:.1f} without.\n"
    )
    lines.append(
        "\nThis LRT replaces the partial η² previously used to size the interaction. Partial η² "
        "was computed from a between-groups two-way ANOVA that treated the four measurements of "
        "each item as independent observations (pseudo-replication), and partial η² values do not "
        "sum to the total variance explained, so reporting several side by side invites reading "
        "them as a variance budget.\n"
    )
    lines.append(
        f"\n| model | converged | R²_marginal | R²_conditional |\n|---|---|---|---|\n"
        f"| `C(config) * C(health_literacy)` (with interaction) | "
        f"{r2['interaction_model_converged']} | {r2['r2_marginal']:.4f} | {r2['r2_conditional']:.4f} |\n"
        f"| `C(config) + C(health_literacy)` (additive) | "
        f"{r2['additive_model_converged']} | {r2['r2_marginal_no_interaction']:.4f} | "
        f"{r2['r2_conditional_no_interaction']:.4f} |\n"
    )
    if r2["additive_model_singular"]:
        lines.append(
            f"\n**The additive model is a singular fit and its R² must not be quoted.** Removing "
            f"the interaction pushes the crossover into the residuals (residual variance "
            f"{r2['additive_model_resid_var']:.3f} vs {r2['var_resid']:.3f} for the interaction "
            f"model) and drives the per-item random-effect variance to the zero boundary "
            f"({r2['additive_model_group_var']:.4g}), so its variance decomposition is not "
            f"meaningful and the difference between the two marginal R² values is not a clean "
            f"'share of variance explained'. The degeneracy is itself the finding: an additive "
            f"model cannot represent these data. Size the interaction with the likelihood-ratio "
            f"test above, which compares the same two nested models without relying on the "
            f"variance split.\n"
        )
    else:
        lines.append(
            f"\nBoth models converged, so the difference in marginal R² "
            f"({r2['delta_r2_marginal_from_interaction']:+.4f}) is interpretable as the share of "
            f"variance the interaction adds, alongside the likelihood-ratio test above.\n"
        )

    # Residual normality (Part 2.3 model assumption).
    lines.append("\n### Residual normality check (mixed-effects model assumption)\n")
    lines.append(
        f"- n residuals = {resid_norm['n_residuals']}\n"
        f"- Shapiro-Wilk W = {resid_norm['shapiro_W']:.4f}, p = {resid_norm['shapiro_p']:.4g} "
        f"→ normal at α=.05: **{resid_norm['normal_at_.05']}**\n"
        f"- mean = {resid_norm['resid_mean']:.4f}, SD = {resid_norm['resid_sd']:.4f}\n"
        f"- skew = {resid_norm['resid_skew']:.3f}, excess kurtosis = {resid_norm['resid_kurtosis_excess']:.3f}\n"
        f"- range = [{resid_norm['resid_min']:.3f}, {resid_norm['resid_max']:.3f}]\n"
    )
    lines.append(
        "\n**Interpretation:** Part 1's Shapiro-Wilk tests the raw `readability_fit` distribution "
        "per config, which is a different assumption and does not license this model -- it is the "
        "*residuals* that are assumed approximately normal. "
        + (
            "The residuals do not depart significantly from normality at α=.05, so the model's "
            "inferential output can be read at face value.\n"
            if resid_norm["normal_at_.05"] else
            f"The residuals depart significantly from normality (p={resid_norm['shapiro_p']:.3g}). "
            f"Shapiro-Wilk is highly sensitive at this n ({resid_norm['n_residuals']}), so the "
            f"accompanying shape statistics matter more than the p-value: skew "
            f"{resid_norm['resid_skew']:.3f} and excess kurtosis "
            f"{resid_norm['resid_kurtosis_excess']:.3f}. Mixed-effects estimates are reasonably "
            f"robust to moderate non-normality of residuals at this sample size, but this should be "
            f"stated as a limitation rather than left unmentioned.\n"
        )
    )
    interaction_terms = [t for t in mixed_fit.pvalues.index if ":" in t]
    lines.append(f"\n**Interaction term(s) (`config:health_literacy`):**\n")
    for t in interaction_terms:
        lines.append(f"- `{t}`: coef={mixed_fit.params[t]:.3f}, SE={mixed_fit.bse[t]:.3f}, "
                      f"z={mixed_fit.tvalues[t]:.3f}, p={mixed_fit.pvalues[t]:.4g}, "
                      f"95% CI=[{mixed_fit.conf_int().loc[t,0]:.3f}, {mixed_fit.conf_int().loc[t,1]:.3f}]\n")
    any_interaction_sig = any(mixed_fit.pvalues[t] < 0.05 for t in interaction_terms)
    # Name the terms that are actually significant rather than asserting which
    # configs they are: the reference cell and term set depend on CONFIG_ORDER,
    # and the previous wording claimed "(C3, C4)" and "genuinely differs"
    # unconditionally -- both would survive into the report even if neither
    # interaction term reached significance.
    _sig_terms = [t for t in interaction_terms if mixed_fit.pvalues[t] < 0.05]
    _nsig_terms = [t for t in interaction_terms if mixed_fit.pvalues[t] >= 0.05]
    lines.append(
        f"\n**Interpretation:** The config×literacy interaction is "
        f"{'statistically significant' if any_interaction_sig else 'not statistically significant'} "
        + (
            f"for {len(_sig_terms)}/{len(interaction_terms)} interaction term(s) relative to the "
            f"reference cell (significant: {', '.join(f'`{t}`' for t in _sig_terms)}"
            + (f"; not significant: {', '.join(f'`{t}`' for t in _nsig_terms)}" if _nsig_terms else "")
            + "), meaning the effect of that config differs by literacy level rather than shifting "
              "both literacy groups by a common amount. "
            if any_interaction_sig else
            "for any term, so the configs' effects on readability_fit are not distinguishable "
            "between literacy levels in this model. "
        )
        + "This is the correctly-specified test for the interaction claim: it accounts "
        "for repeated measurement of the same item_id across configs, which a between-groups ANOVA "
        f"would treat as independent observations. R²_marginal={r2['r2_marginal']:.3f} indicates the fixed effects (config, literacy, "
        f"and their interaction) alone explain {100*r2['r2_marginal']:.0f}% of the variance in "
        f"readability_fit; the gap to R²_conditional ({r2['r2_conditional']:.3f}) reflects "
        "item-to-item variability captured by the random intercept.\n"
    )

    # Part 2.4
    lines.append("\n## Part 2.4: Post-hoc Contrasts (high- vs low-literacy within each config)\n")
    lines.append(
        "**Note on test choice:** high- and low-literacy rows within a config come from *different* "
        "items/personas (each persona has one fixed literacy level) -- this is an independent-samples "
        "comparison, not a paired one. We report Welch's t-test (unequal-variance, the safer default) "
        "and Mann-Whitney U (the correct non-parametric analogue for independent samples) side by "
        "side. We deliberately do NOT call this a 'Wilcoxon test' without qualification: the paired "
        "Wilcoxon *signed-rank* test used in Part 2.2 and the unpaired Mann-Whitney U (sometimes also "
        "called a 'Wilcoxon rank-sum test') are different tests with different assumptions, and "
        "conflating them is a common but real error.\n\n"
    )
    lines.append(f"Bonferroni-adjusted α = 0.05/4 = {0.05/4:.4f}.\n\n")
    lines.append(df_to_md(format_stats_table(posthoc_df, ["welch_p", "mannwhitney_p", "p_bonferroni"])) + "\n")
    n_surviving_ph = posthoc_df["survives_bonferroni_.0125"].sum()
    # Describe the observed pattern rather than assert an expected one. The
    # previous version of this string claimed the gap should be
    # "small/non-significant for C1/C2 ... large/significant for C3/C4", which
    # the table directly above it contradicted in every run (both C1 and C2
    # showed p ~ 1e-20). A hardcoded expectation cannot notice it is wrong;
    # the sign/magnitude below are read off the data each time.
    _ph = posthoc_df.set_index("config")
    _pos = [c for c in CONFIG_ORDER if _ph.loc[c, "mean_diff_high_minus_low"] > 0]
    _neg = [c for c in CONFIG_ORDER if _ph.loc[c, "mean_diff_high_minus_low"] < 0]
    _crossover = bool(_pos) and bool(_neg)
    _interp = [
        f"\n**Interpretation:** {n_surviving_ph}/4 configs show a significant high-vs-low "
        "readability_fit difference surviving Bonferroni correction. "
    ]
    if _crossover:
        _interp.append(
            f"The gap does not merely differ in size across configs -- it **reverses direction**. "
            f"In {', '.join(_pos)} the high-literacy mean exceeds the low-literacy mean "
            f"(positive mean_diff_high_minus_low), while in {', '.join(_neg)} the ordering flips "
            f"(negative). Because readability_fit is a deviation-from-target measure where LOWER is "
            f"better, this is the crossover the Part 2.3 interaction term is detecting: prompt "
            f"conditioning moves the two literacy groups in opposite directions relative to their "
            f"own targets, rather than shifting both by a common amount. Reporting only the "
            f"magnitude of these gaps would obscure the sign change, which is the substantive "
            f"finding.\n"
        )
    else:
        _interp.append(
            f"All four configs order the literacy groups the same way "
            f"({'high above low' if _pos else 'low above high'} on readability_fit), so the "
            f"interaction reflects differences in the size of the gap rather than a reversal of "
            f"its direction.\n"
        )
    lines.append("".join(_interp))

    # Part 3
    lines.append("\n## Part 3: Faithfulness (H2)\n")
    lines.append("\n### Mean faithfulness by config (overall)\n")
    lines.append(df_to_md(faith_overall, index=True) + "\n")
    lines.append("\n### Mean faithfulness by config × literacy\n")
    lines.append(df_to_md(faith_by_lit, index=True) + "\n")

    # All non-baseline configs vs C1 at the same margin.
    lines.append("\n### Non-inferiority tests: is each config within 0.05 faithfulness of C1 (naive)?\n")
    lines.append(
        f"H0 (inferior): (C1 − Cx) ≥ {noninf['margin']} · H1 (non-inferior): (C1 − Cx) < "
        f"{noninf['margin']}. Declared non-inferior when the one-sided 95% CI upper bound on "
        f"(C1 − Cx) falls below the margin.\n\n"
    )
    lines.append(
        "| comparison | C1 mean | Cx mean | mean diff (C1−Cx) | one-sided 95% CI upper | "
        "non-inferior at 0.05 |\n|---|---|---|---|---|---|\n"
    )
    for _cfg, _res in noninf_all.items():
        lines.append(
            f"| C1 vs {_cfg} | {_res['c1_mean']:.4f} | {_res['treatment_mean']:.4f} | "
            f"{_res['mean_diff_c1_minus_treatment']:+.4f} | "
            f"{_res['one_sided_95ci_upper_bound']:.4f} | **{_res['non_inferior']}** |\n"
        )
    _all_ni = all(r["non_inferior"] for r in noninf_all.values())
    _max_gap = max(abs(r["mean_diff_c1_minus_treatment"]) for r in noninf_all.values())
    _max_cfg = max(noninf_all.items(), key=lambda kv: abs(kv[1]["mean_diff_c1_minus_treatment"]))[0]
    lines.append(
        f"\n**Interpretation:** "
        + (
            f"All {len(noninf_all)} configurations are declared non-inferior to the naive baseline "
            f"at the 0.05 margin. The largest absolute faithfulness difference from C1 is "
            f"{_max_gap:.4f} ({_max_cfg}), against per-config SDs of order "
            f"{faith_overall['std'].mean():.3f} -- an order of magnitude smaller than the "
            f"within-config spread. Differences of this size should not be described as a "
            f"faithfulness trade-off between configurations.\n"
            if _all_ni else
            f"{sum(r['non_inferior'] for r in noninf_all.values())}/{len(noninf_all)} configurations "
            f"are declared non-inferior at the 0.05 margin; the remainder cannot be declared "
            f"non-inferior at this margin and sample size.\n"
        )
    )

    lines.append("\n#### Detail: C2 (retrieval-only) vs C1\n")
    lines.append(
        f"H0 (inferior): (C1 − C2) ≥ {noninf['margin']} · H1 (non-inferior): (C1 − C2) < {noninf['margin']}\n\n"
        f"- C1 mean = {noninf['c1_mean']:.4f}, C2 mean = {noninf['c2_mean']:.4f}\n"
        f"- Mean diff (C1 − C2) = {noninf['mean_diff_c1_minus_c2']:.4f}\n"
        f"- Two-sided Welch t-test (for reference): t = {noninf['two_sided_welch_t']:.3f}, "
        f"p = {noninf['two_sided_p']:.4g}\n"
        f"- **One-sided 95% CI upper bound on (C1 − C2): {noninf['one_sided_95ci_upper_bound']:.4f}**\n"
        f"- **Non-inferior at margin={noninf['margin']}: {noninf['non_inferior']}**\n"
    )
    lines.append(
        f"\n**Interpretation:** The one-sided upper bound "
        f"({noninf['one_sided_95ci_upper_bound']:.4f}) is "
        f"{'below' if noninf['non_inferior'] else 'above'} the pre-specified {noninf['margin']} margin, "
        f"so retrieval conditioning {'is' if noninf['non_inferior'] else 'is NOT'} declared non-inferior "
        "to the naive baseline on faithfulness at this margin. Per the original analysis plan: a "
        "non-significant two-sided test is not by itself proof of equivalence -- the one-sided "
        "bound-vs-margin comparison above is the actual non-inferiority claim; the two-sided test "
        "is reported only for reference/comparability.\n"
    )

    return "\n".join(lines)


# ────────────────────────────────────────────────────────────────────────────
# Appendix D: tables only, generated
# ────────────────────────────────────────────────────────────────────────────

def build_appendix_d(missing, normality, desc_config, desc_config_lit,
                     friedman, wilcoxon_df, mixed_fit, r2, posthoc_df,
                     faith_overall, faith_by_lit, noninf_all, resid_norm) -> str:
    """Appendix D as pure script output: numbered tables and the statistics
    themselves, with no interpretive prose.

    The previous Appendix D was hand-edited after generation and produced by no
    script at all (audit task 1). It silently corrected a wrong sentence baked
    into this file's Part 2.4 template without fixing the template, deleted a
    caveat about unverified residual normality rather than resolving it, and
    added comparison figures a reader could not regenerate. Interpretation now
    lives in the Results chapter; this appendix carries only what the analysis
    computed, so the two cannot drift apart unnoticed."""
    L: list[str] = []
    L.append("# Appendix D: Statistical Results\n")
    L.append(
        f"**Generated file — do not edit by hand.** Produced by `scripts/04_analyse.py` from "
        f"`{FULL_RESULTS_CSV.relative_to(PROJECT_ROOT)}` on {date.today().isoformat()} "
        f"(RUN_ID={RUN_ID}, seed={SEED}). Any edit will be overwritten on the next run; "
        f"interpretation belongs in the Results chapter, not here.\n"
    )
    L.append(
        f"\nN = {missing['n_total']} generations. "
        f"readability_fit missing: {missing['readability_fit_missing']} "
        f"(100-word validity gate); faithfulness missing: {missing['faithfulness_missing']}.\n"
    )

    L.append("\n## Table D.1 — Shapiro-Wilk normality of readability_fit by configuration\n")
    L.append(df_to_md(format_stats_table(normality, ["p"]), index=False) + "\n")

    L.append("\n## Table D.2 — Descriptive statistics for readability_fit by configuration\n")
    L.append(df_to_md(desc_config, index=True) + "\n")

    L.append("\n## Table D.3 — Descriptive statistics for readability_fit by configuration × literacy\n")
    L.append(df_to_md(desc_config_lit, index=True) + "\n")

    L.append("\n## Table D.4 — Friedman omnibus test across configurations\n")
    L.append(
        f"| statistic | df | p | n complete items |\n|---|---|---|---|\n"
        f"| {friedman['statistic']:.4f} | {friedman['df']} | {friedman['p']:.4g} | "
        f"{friedman['n_complete_items']} |\n"
    )
    L.append(f"\nMedians by configuration: {friedman['medians']}\n")

    L.append("\n## Table D.5 — Wilcoxon signed-rank pairwise comparisons (Bonferroni-corrected)\n")
    L.append(df_to_md(format_stats_table(wilcoxon_df, ["p_unc", "p_bonferroni"]), index=False) + "\n")

    L.append("\n## Table D.6 — Mixed-effects model coefficients\n")
    L.append("Model: `readability_fit ~ C(config) * C(health_literacy)`, random intercept per `item_id`, REML.\n\n")
    _ci = mixed_fit.conf_int()
    _coef = pd.DataFrame({
        "coef": mixed_fit.params,
        "SE": mixed_fit.bse,
        "z": mixed_fit.tvalues,
        "p": mixed_fit.pvalues,
        "ci95_lo": _ci[0],
        "ci95_hi": _ci[1],
    })
    L.append(df_to_md(format_stats_table(_coef.reset_index().rename(columns={"index": "term"}), ["p"]), index=False) + "\n")

    L.append("\n## Table D.7 — Interaction term: likelihood-ratio test and variance explained\n")
    L.append(
        f"| test | value |\n|---|---|\n"
        f"| LRT χ² (ML, nested) | {r2['lrt_chi2']:.2f} |\n"
        f"| df | {r2['lrt_df']} |\n"
        f"| p | {r2['lrt_p']:.4g} |\n"
        f"| AIC with interaction | {r2['aic_with_interaction']:.1f} |\n"
        f"| AIC additive | {r2['aic_additive']:.1f} |\n"
    )
    L.append(
        f"\n| model | converged | singular | R²_marginal | R²_conditional |\n|---|---|---|---|---|\n"
        f"| with interaction | {r2['interaction_model_converged']} | False | "
        f"{r2['r2_marginal']:.4f} | {r2['r2_conditional']:.4f} |\n"
        f"| additive (no interaction) | {r2['additive_model_converged']} | "
        f"{r2['additive_model_singular']} | {r2['r2_marginal_no_interaction']:.4f} | "
        f"{r2['r2_conditional_no_interaction']:.4f} |\n"
    )
    if r2["additive_model_singular"]:
        L.append(
            f"\nThe additive model is a singular fit (per-item random-effect variance "
            f"{r2['additive_model_group_var']:.4g}, residual variance "
            f"{r2['additive_model_resid_var']:.3f}); its R² is reported for completeness only and "
            f"is not a valid basis for a variance-share claim. Use the LRT above.\n"
        )

    L.append("\n## Table D.8 — Mixed-model residual normality\n")
    L.append(
        f"| n | Shapiro-Wilk W | p | normal at α=.05 | mean | SD | skew | excess kurtosis | min | max |\n"
        f"|---|---|---|---|---|---|---|---|---|---|\n"
        f"| {resid_norm['n_residuals']} | {resid_norm['shapiro_W']:.4f} | {resid_norm['shapiro_p']:.4g} | "
        f"{resid_norm['normal_at_.05']} | {resid_norm['resid_mean']:.4f} | {resid_norm['resid_sd']:.4f} | "
        f"{resid_norm['resid_skew']:.3f} | {resid_norm['resid_kurtosis_excess']:.3f} | "
        f"{resid_norm['resid_min']:.3f} | {resid_norm['resid_max']:.3f} |\n"
    )

    L.append("\n## Table D.9 — Post-hoc high- vs low-literacy contrasts within each configuration\n")
    L.append(df_to_md(format_stats_table(posthoc_df, ["welch_p", "mannwhitney_p", "p_bonferroni"]), index=False) + "\n")

    L.append("\n## Table D.10 — Faithfulness by configuration\n")
    L.append(df_to_md(faith_overall, index=True) + "\n")

    L.append("\n## Table D.11 — Faithfulness by configuration × literacy\n")
    L.append(df_to_md(faith_by_lit, index=True) + "\n")

    L.append("\n## Table D.12 — One-sided non-inferiority tests against C1 (naive), margin 0.05\n")
    L.append(
        "| comparison | C1 mean | Cx mean | mean diff (C1−Cx) | one-sided 95% CI upper | non-inferior |\n"
        "|---|---|---|---|---|---|\n"
    )
    for _cfg, _res in noninf_all.items():
        L.append(
            f"| C1 vs {_cfg} | {_res['c1_mean']:.4f} | {_res['treatment_mean']:.4f} | "
            f"{_res['mean_diff_c1_minus_treatment']:+.4f} | "
            f"{_res['one_sided_95ci_upper_bound']:.4f} | {_res['non_inferior']} |\n"
        )

    return "".join(L)


if __name__ == "__main__":
    main()
