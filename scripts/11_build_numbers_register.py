#!/usr/bin/env python3
"""
11_build_numbers_register.py -- Build the numbers register.

Every figure that may appear in the manuscript gets one row recording its
value, the precision it should be quoted at, the machine output it came from,
where in that output to find it, and which script generated it.

The register is populated by RE-RUNNING the analysis functions, never by
reading a prose document. That direction is the whole point: a number enters
the manuscript only if it can be traced back to code, so the register cannot
inherit an error from a draft that a human typed.

Derived figures (differences, percentage changes) additionally record the
arithmetic and both inputs, so a reader can check the derivation without
recomputing it.

Writes results/run_<RUN_ID>/11_numbers_register.csv.

Run from the project root: ./venv/bin/python3 scripts/11_build_numbers_register.py
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import date
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from personalised_rag.config import FULL_RESULTS_CSV, RESULTS_DIR, RUN_ID


def _load(script_name: str, mod_name: str):
    """Import a numeric-prefixed script (not a valid Python identifier)."""
    spec = importlib.util.spec_from_file_location(
        mod_name, PROJECT_ROOT / "scripts" / script_name
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


A = _load("04_analyse.py", "_analyse")
S = _load("10_supplementary_analyses.py", "_supp")

REGISTER_PATH = RESULTS_DIR / "11_numbers_register.csv"
TODAY = date.today().isoformat()

STATS_REPORT = "results/run_%s/04_statistical_analysis_report.md" % RUN_ID
APPENDIX_D = "results/run_%s/04_appendix_D_statistical_results.md" % RUN_ID
SUPP_REPORT = "results/run_%s/10_supplementary_analyses.md" % RUN_ID
DATASET = "results/run_%s/03_full_results.csv" % RUN_ID

rows: list[dict] = []


def reg(claim_id, value, precision, source_file, source_locator,
        generating_script, notes="", derivation="", input_a="", input_b=""):
    rows.append({
        "claim_id": claim_id,
        "value": value,
        "precision": precision,
        "source_file": source_file,
        "source_locator": source_locator,
        "generating_script": generating_script,
        "date_verified": TODAY,
        "notes": notes,
        "derivation": derivation,
        "derivation_input_a": input_a,
        "derivation_input_b": input_b,
    })


def main() -> None:
    df, valid = A.load_data()

    # ── dataset shape ────────────────────────────────────────────────────
    missing = A.missing_value_check(df)
    reg("dataset.n_generations", len(df), 0, DATASET, "row count", "scripts/03_run_full.py")
    reg("dataset.n_items", df["item_id"].nunique(), 0, DATASET, "distinct item_id", "scripts/03_run_full.py")
    reg("dataset.n_configs", df["config"].nunique(), 0, DATASET, "distinct config", "scripts/03_run_full.py")
    reg("dataset.n_conditions", df["condition"].nunique(), 0, DATASET, "distinct condition", "scripts/03_run_full.py")
    reg("dataset.readability_fit_missing", missing["readability_fit_missing"], 0,
        STATS_REPORT, "Part 1 missing-value check", "scripts/04_analyse.py",
        "100-word validity gate")
    reg("dataset.faithfulness_missing", missing["faithfulness_missing"], 0,
        STATS_REPORT, "Part 1 missing-value check", "scripts/04_analyse.py")
    for cond, n in df.drop_duplicates("item_id")["condition"].value_counts().items():
        reg(f"dataset.items.{cond.replace(' ', '_')}", n, 0, DATASET,
            f"distinct item_id where condition={cond}", "scripts/03_run_full.py")

    docs = S.part_a2_document_counts(df)
    for cond, r in docs.iterrows():
        key = cond.replace(" ", "_")
        reg(f"dataset.source_documents.{key}", int(r["n_source_documents"]), 0,
            SUPP_REPORT, "Part A2", "scripts/10_supplementary_analyses.py")
        reg(f"dataset.max_items_per_document.{key}", int(r["max_items_from_one_document"]), 0,
            SUPP_REPORT, "Part A2", "scripts/10_supplementary_analyses.py",
            "cap is MAX_QA_PER_SOURCE_DOC=3")

    # ── Part 1: normality + descriptives ─────────────────────────────────
    norm = A.normality_by_config(valid)
    for _, r in norm.iterrows():
        reg(f"normality.{r['config']}.shapiro_W", round(r["shapiro_W"], 4), 4,
            APPENDIX_D, "Table D.1", "scripts/04_analyse.py")
        reg(f"normality.{r['config']}.p", r["p"], 4, APPENDIX_D, "Table D.1",
            "scripts/04_analyse.py", "raw readability_fit, not model residuals")

    desc = A.descriptives_by_config(valid)
    for cfg, r in desc.iterrows():
        for stat in ("n", "mean", "std", "median"):
            reg(f"readability_fit.{cfg}.{stat}", r[stat], 0 if stat == "n" else 3,
                APPENDIX_D, "Table D.2", "scripts/04_analyse.py")

    desc_lit = A.descriptives_by_config_literacy(valid)
    for (cfg, lit), r in desc_lit.iterrows():
        for stat in ("n", "mean", "std", "median"):
            reg(f"readability_fit.{cfg}.{lit}.{stat}", r[stat], 0 if stat == "n" else 3,
                APPENDIX_D, "Table D.3", "scripts/04_analyse.py")

    # ── Part 2.1 Friedman ────────────────────────────────────────────────
    fr = A.friedman_test(valid)
    reg("friedman.statistic", round(fr["statistic"], 4), 3, APPENDIX_D, "Table D.4", "scripts/04_analyse.py")
    reg("friedman.df", fr["df"], 0, APPENDIX_D, "Table D.4", "scripts/04_analyse.py")
    reg("friedman.p", fr["p"], 4, APPENDIX_D, "Table D.4", "scripts/04_analyse.py")
    reg("friedman.n_complete_items", fr["n_complete_items"], 0, APPENDIX_D, "Table D.4",
        "scripts/04_analyse.py", "complete-case items across all 4 configs")

    # ── Part 2.2 Wilcoxon pairwise ───────────────────────────────────────
    wil = A.wilcoxon_pairwise(valid)
    for _, r in wil.iterrows():
        key = r["comparison"].replace(" vs ", "_vs_")
        for col, prec in [("n", 0), ("W", 1), ("p_unc", 4), ("p_bonferroni", 4),
                          ("rank_biserial_r", 3), ("cohens_d_z", 3), ("median_diff", 3)]:
            reg(f"wilcoxon.{key}.{col}", r[col], prec, APPENDIX_D, "Table D.5", "scripts/04_analyse.py")

    # ── Part 2.3 mixed model ─────────────────────────────────────────────
    fit, r2 = A.mixed_effects_model(valid)
    ci = fit.conf_int()
    for term in fit.params.index:
        safe = term.replace("C(config)[T.", "").replace("C(health_literacy)[T.", "").replace("]", "").replace(":", "_x_")
        reg(f"mixed.{safe}.coef", round(fit.params[term], 4), 3, APPENDIX_D, "Table D.6", "scripts/04_analyse.py")
        reg(f"mixed.{safe}.se", round(fit.bse[term], 4), 3, APPENDIX_D, "Table D.6", "scripts/04_analyse.py")
        reg(f"mixed.{safe}.z", round(fit.tvalues[term], 4), 3, APPENDIX_D, "Table D.6", "scripts/04_analyse.py")
        reg(f"mixed.{safe}.p", fit.pvalues[term], 4, APPENDIX_D, "Table D.6", "scripts/04_analyse.py")
        reg(f"mixed.{safe}.ci95_lo", round(ci.loc[term, 0], 4), 3, APPENDIX_D, "Table D.6", "scripts/04_analyse.py")
        reg(f"mixed.{safe}.ci95_hi", round(ci.loc[term, 1], 4), 3, APPENDIX_D, "Table D.6", "scripts/04_analyse.py")

    reg("r2.marginal", round(r2["r2_marginal"], 4), 3, APPENDIX_D, "Table D.7", "scripts/04_analyse.py")
    reg("r2.conditional", round(r2["r2_conditional"], 4), 3, APPENDIX_D, "Table D.7", "scripts/04_analyse.py")
    reg("r2.marginal_no_interaction", round(r2["r2_marginal_no_interaction"], 4), 3,
        APPENDIX_D, "Table D.7", "scripts/04_analyse.py", "additive model")
    reg("r2.conditional_no_interaction", round(r2["r2_conditional_no_interaction"], 4), 3,
        APPENDIX_D, "Table D.7", "scripts/04_analyse.py")
    # NOT registered: delta in marginal R^2. The additive model is a singular
    # fit on this data (random-effect variance at the zero boundary), so the
    # delta is not a valid variance-share claim and must not become quotable
    # by appearing here. The LRT below is the registered statistic instead.
    reg("lrt.chi2", round(r2["lrt_chi2"], 2), 2, APPENDIX_D, "Table D.7", "scripts/04_analyse.py",
        "likelihood-ratio test, ML fits, interaction vs additive")
    reg("lrt.df", r2["lrt_df"], 0, APPENDIX_D, "Table D.7", "scripts/04_analyse.py")
    reg("lrt.p", r2["lrt_p"], 4, APPENDIX_D, "Table D.7", "scripts/04_analyse.py")
    reg("lrt.aic_with_interaction", round(r2["aic_with_interaction"], 1), 1,
        APPENDIX_D, "Table D.7", "scripts/04_analyse.py")
    reg("lrt.aic_additive", round(r2["aic_additive"], 1), 1,
        APPENDIX_D, "Table D.7", "scripts/04_analyse.py")

    # ── residual normality ───────────────────────────────────────────────
    rn = A.residual_normality_check(fit)
    for k, prec in [("n_residuals", 0), ("shapiro_W", 4), ("shapiro_p", 4),
                    ("resid_mean", 4), ("resid_sd", 4), ("resid_skew", 3),
                    ("resid_kurtosis_excess", 3), ("resid_min", 3), ("resid_max", 3)]:
        reg(f"residuals.{k}", rn[k], prec, APPENDIX_D, "Table D.8", "scripts/04_analyse.py")

    # ── Part 2.4 post-hoc ────────────────────────────────────────────────
    ph = A.posthoc_high_vs_low_within_config(valid)
    for _, r in ph.iterrows():
        cfg = r["config"]
        for col, prec in [("n_high", 0), ("n_low", 0), ("mean_high", 3), ("mean_low", 3),
                          ("welch_t", 3), ("welch_p", 4), ("p_bonferroni", 4), ("cohens_d", 3)]:
            reg(f"posthoc.{cfg}.{col}", r[col], prec, APPENDIX_D, "Table D.9", "scripts/04_analyse.py")
        reg(f"posthoc.{cfg}.mean_diff_high_minus_low", round(r["mean_diff_high_minus_low"], 4), 3,
            APPENDIX_D, "Table D.9", "scripts/04_analyse.py",
            "crossover in raw readability_fit units; sign flips between C1/C2 and C3/C4",
            derivation="mean_high - mean_low",
            input_a=round(r["mean_high"], 4), input_b=round(r["mean_low"], 4))

    # ── Part 3 faithfulness ──────────────────────────────────────────────
    fo, fl = A.faithfulness_descriptives(df)
    for cfg, r in fo.iterrows():
        for stat in ("n", "mean", "std"):
            reg(f"faithfulness.{cfg}.{stat}", r[stat], 0 if stat == "n" else 4,
                APPENDIX_D, "Table D.10", "scripts/04_analyse.py")
    for (cfg, lit), r in fl.iterrows():
        for stat in ("n", "mean", "std"):
            reg(f"faithfulness.{cfg}.{lit}.{stat}", r[stat], 0 if stat == "n" else 4,
                APPENDIX_D, "Table D.11", "scripts/04_analyse.py")

    noninf_all = {c: A.non_inferiority_test(df, treatment=c)
                  for c in A.CONFIG_ORDER if c != "C1_naive"}
    for cfg, res in noninf_all.items():
        reg(f"noninf.C1_vs_{cfg}.treatment_mean", round(res["treatment_mean"], 4), 4,
            APPENDIX_D, "Table D.12", "scripts/04_analyse.py")
        reg(f"noninf.C1_vs_{cfg}.mean_diff", round(res["mean_diff_c1_minus_treatment"], 4), 4,
            APPENDIX_D, "Table D.12", "scripts/04_analyse.py",
            "positive => this config less faithful than C1",
            derivation="C1 mean - treatment mean",
            input_a=round(res["c1_mean"], 4), input_b=round(res["treatment_mean"], 4))
        reg(f"noninf.C1_vs_{cfg}.ci95_upper", round(res["one_sided_95ci_upper_bound"], 4), 4,
            APPENDIX_D, "Table D.12", "scripts/04_analyse.py")
    reg("noninf.margin", 0.05, 2, APPENDIX_D, "Table D.12", "scripts/04_analyse.py",
        "pre-specified non-inferiority margin")

    # ── supplementary: M1 retrieval check ────────────────────────────────
    m1 = S.part_b2_m1_delta(df)
    for cfg, r in m1.iterrows():
        reg(f"m1.{cfg}.retrieved_median_fkgl_high", r["high"], 3, SUPP_REPORT, "Part B2",
            "scripts/10_supplementary_analyses.py")
        reg(f"m1.{cfg}.retrieved_median_fkgl_low", r["low"], 3, SUPP_REPORT, "Part B2",
            "scripts/10_supplementary_analyses.py")
        reg(f"m1.{cfg}.low_minus_high", r["low_minus_high"], 3, SUPP_REPORT, "Part B2",
            "scripts/10_supplementary_analyses.py",
            "negative => low-literacy personas received easier passages",
            derivation="retrieved_median_fkgl(low) - retrieved_median_fkgl(high)",
            input_a=r["low"], input_b=r["high"])

    # ── supplementary: per-condition faithfulness ────────────────────────
    pcf = S.part_c_per_condition_faithfulness(df)
    for (cond, cfg), r in pcf.iterrows():
        key = cond.replace(" ", "_")
        reg(f"faithfulness.by_condition.{key}.{cfg}.mean", r["mean"], 4,
            SUPP_REPORT, "Part C", "scripts/10_supplementary_analyses.py")

    # ── per-condition readability_fit (supplementary Part A) ─────────────
    pcr = S.part_a_per_condition_readability(valid)
    for (cond, cfg, lit), r in pcr.iterrows():
        key = cond.replace(" ", "_")
        for stat in ("n", "mean", "std"):
            reg(f"readability_fit.by_condition.{key}.{cfg}.{lit}.{stat}",
                r[stat], 0 if stat == "n" else 3,
                SUPP_REPORT, "Part A", "scripts/10_supplementary_analyses.py")

    # ── design constants quoted in Methods/Results prose ─────────────────
    from personalised_rag.config import (MIN_WORDS_FOR_SCORING, TARGET_GRADE,
                                         MAX_QA_PER_SOURCE_DOC, MIN_ANSWER_CHARS)
    CFG = "personalised_rag/config.py"
    reg("design.min_words_for_scoring", MIN_WORDS_FOR_SCORING, 0, CFG,
        "MIN_WORDS_FOR_SCORING", CFG, "readability validity gate")
    for lit, grade in TARGET_GRADE.items():
        reg(f"design.target_grade.{lit}", grade, 0, CFG, "TARGET_GRADE", CFG)
    reg("design.max_qa_per_source_doc", MAX_QA_PER_SOURCE_DOC, 0, CFG,
        "MAX_QA_PER_SOURCE_DOC", CFG)
    reg("design.min_answer_chars", MIN_ANSWER_CHARS, 0, CFG, "MIN_ANSWER_CHARS", CFG)

    # ── derived percentages quoted in prose ──────────────────────────────
    reg("derived.readability_fit_missing_pct",
        round(100 * missing["readability_fit_missing"] / len(df), 1), 1,
        STATS_REPORT, "Part 1 missing-value check", "scripts/04_analyse.py",
        derivation="readability_fit_missing / n_generations * 100",
        input_a=missing["readability_fit_missing"], input_b=len(df))
    # Magnitudes of the M1 deltas, for prose phrased as "N grades lower".
    for cfg in A.CONFIG_ORDER:
        d = float(m1.loc[cfg, "low_minus_high"])
        reg(f"m1.{cfg}.low_minus_high_magnitude", round(abs(d), 3), 3,
            SUPP_REPORT, "Part B2", "scripts/10_supplementary_analyses.py",
            "absolute value of the signed delta, for prose phrased as 'N grades lower'",
            derivation="abs(low_minus_high)", input_a=d, input_b="")

    # ── corpus and index constants quoted in Methods ─────────────────────
    import json as _json
    from personalised_rag.config import (STUDY_CORPUS_FILE, CHUNKED_FILE,
                                         CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS,
                                         QA_PAIRS_PER_CONDITION, EMBED_DIM)
    from config import CORPUS_FILE
    IDX = "scripts/01_build_index.py"
    raw = [_json.loads(l) for l in open(CORPUS_FILE) if l.strip()]
    seen, ded = set(), 0
    for rr in raw:
        k = (rr.get("question", ""), rr.get("answer", ""))
        if k not in seen:
            seen.add(k); ded += 1
    reg("corpus.medquad_records_distributed", len(raw), 0, str(CORPUS_FILE.name),
        "record count", IDX, "as distributed, before de-duplication")
    reg("corpus.medquad_records_deduped", ded, 0, str(CORPUS_FILE.name),
        "after exact question+answer de-duplication", IDX)
    study = [_json.loads(l) for l in open(STUDY_CORPUS_FILE) if l.strip()]
    reg("corpus.study_qa_pairs", len(study), 0, "data/study/study_corpus.jsonl",
        "record count", IDX)
    chunks = sum(1 for l in open(CHUNKED_FILE) if l.strip())
    reg("corpus.study_chunks", chunks, 0, "data/study/study_chunks_fkgl.jsonl",
        "record count", IDX)
    by_cond = {}
    for rr in study:
        by_cond[rr["condition"]] = by_cond.get(rr["condition"], 0) + 1
    for cond, n in by_cond.items():
        reg(f"corpus.indexed.{cond.replace(' ', '_')}", n, 0,
            "data/study/study_corpus.jsonl", f"records where condition={cond}", IDX)
    reg("design.chunk_size_words", CHUNK_SIZE_WORDS, 0, CFG, "CHUNK_SIZE_WORDS", CFG)
    reg("design.chunk_overlap_words", CHUNK_OVERLAP_WORDS, 0, CFG, "CHUNK_OVERLAP_WORDS", CFG)
    reg("design.qa_pairs_per_condition_target", QA_PAIRS_PER_CONDITION, 0, CFG,
        "QA_PAIRS_PER_CONDITION", CFG, "index sampling target, not items generated")
    reg("design.embed_dim", EMBED_DIM, 0, CFG, "EMBED_DIM", CFG)
    from personalised_rag.config import SEED as _SEED, WORD_BAND
    reg("design.seed", _SEED, 0, CFG, "SEED", CFG, "governs sampling and persona generation")
    reg("design.word_band_min", WORD_BAND[0], 0, CFG, "WORD_BAND", CFG)
    reg("design.word_band_max", WORD_BAND[1], 0, CFG, "WORD_BAND", CFG)

    # ── total distinct source documents across the study ─────────────────
    _items = df.drop_duplicates("item_id")
    reg("dataset.source_documents_total", int(_items["source_file"].nunique()), 0,
        DATASET, "distinct source_file across all items", "scripts/03_run_full.py",
        "equals the sum of the per-condition counts, i.e. no document serves two conditions")

    # ── factual audit category counts ─────────────────────────────────────
    # Sourced from the audit rather than a script: the classification is a
    # human judgement, so it is registered with that provenance stated rather
    # than being left as an unsourced number in the manuscript. The audit
    # document itself is not distributed with this repository.
    AUDIT = "manual factual audit of the 48-item review sample "\
            "(2026-08-11; source document not distributed)"
    MANUAL = "manual audit (author classification)"
    for name, n in [("unsupported_clinical_claim", 2), ("fabricated_statistics", 1),
                    ("outdated_guidance", 3), ("ungrounded_but_correct", 2),
                    ("fabricated_precision", 2), ("scope_mismatch", 1),
                    ("retrieval_scaffolding_leak", 1)]:
        reg(f"audit.{name}", n, 0, AUDIT, "Summary of findings", MANUAL)
    reg("audit.items_with_a_finding", 12, 0, AUDIT, "Summary of findings", MANUAL)
    reg("audit.items_audited", 48, 0, AUDIT, "Scope", MANUAL)
    reg("audit.confirmed_hallucinations", 3, 0, AUDIT, "Summary of findings", MANUAL,
        "strict definition: unsupported by the retrieved passage AND wrong or non-standard")
    reg("audit.findings_at_faithfulness_1", 9, 0, AUDIT, "What this audit establishes", MANUAL)
    reg("audit.items_with_a_finding_pct", 25.0, 1, AUDIT, "Summary of findings", MANUAL,
        derivation="items_with_a_finding / items_audited * 100", input_a=12, input_b=48)

    # ── human expert review (script 06) ──────────────────────────────────
    # Read from 06's machine output, not from its prose report.
    import json
    stats_path = RESULTS_DIR / "06_human_review_agreement_stats.json"
    if stats_path.exists():
        hr = json.loads(stats_path.read_text())
        REVIEW = "results/run_%s/06_human_review_agreement.md" % RUN_ID
        S06 = "scripts/06_analyze_reviewer_agreement.py"
        for dim, key in [("medical_accuracy", "descriptives_medical_accuracy_score"),
                         ("clarity", "descriptives_clarity_score")]:
            d = hr[key]
            for stat, prec in [("mean", 2), ("sd", 2), ("min", 0), ("max", 0), ("n", 0)]:
                reg(f"review.{dim}.{stat}", round(d[stat], prec) if prec else d[stat],
                    prec, REVIEW, "Descriptive statistics", S06)
        for name, key in [("clarity_vs_readability_fit", "spearman_clarity_vs_readability_fit"),
                          ("accuracy_vs_faithfulness", "spearman_accuracy_vs_faithfulness")]:
            s = hr[key]
            reg(f"review.spearman.{name}.rho", round(s["rho"], 3), 3, REVIEW,
                "Spearman correlations", S06,
                "readability_fit is a deviation measure (lower better), so a negative "
                "rho against Clarity is the agreeing direction")
            reg(f"review.spearman.{name}.p", round(s["p_value"], 4), 4, REVIEW,
                "Spearman correlations", S06)
            reg(f"review.spearman.{name}.n", s["n"], 0, REVIEW, "Spearman correlations", S06)
        kp = hr["cohens_kappa_acceptability"]
        reg("review.kappa", round(kp["kappa"], 3), 3, REVIEW, "Cohen's kappa", S06,
            "read against the marginals below; skewed marginals drive kappa toward zero")
        reg("review.kappa.n", kp["n"], 0, REVIEW, "Cohen's kappa", S06)
        reg("review.human_acceptable_rate_pct", round(kp["human_acceptable_rate"] * 100, 1), 1,
            REVIEW, "Cohen's kappa", S06)
        reg("review.automated_acceptable_rate_pct", round(kp["automated_acceptable_rate"] * 100, 1), 1,
            REVIEW, "Cohen's kappa", S06)
        if "raw_agreement" in hr:
            ra = hr["raw_agreement"]
            reg("review.percent_agreement", round(ra["percent_agreement"] * 100, 1), 1,
                REVIEW, "Marginal distributions and the 2x2 table", S06,
                derivation="(both_acceptable + both_unacceptable) / n * 100",
                input_a=ra["both_acceptable"] + ra["both_unacceptable"], input_b=ra["n"])
            for cell in ("both_acceptable", "both_unacceptable",
                         "human_only_acceptable", "automated_only_acceptable", "n"):
                reg(f"review.agreement_{cell}", ra[cell], 0, REVIEW,
                    "Marginal distributions and the 2x2 table", S06)

    out = pd.DataFrame(rows)
    dupes = out[out["claim_id"].duplicated()]["claim_id"].tolist()
    assert not dupes, f"duplicate claim_id: {dupes[:5]}"
    REGISTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(REGISTER_PATH, index=False)
    print(f"{len(out)} register entries written -> {REGISTER_PATH}")
    print(f"  derived entries (with arithmetic recorded): {(out['derivation'] != '').sum()}")
    print(f"  distinct generating scripts: {sorted(out['generating_script'].unique())}")


if __name__ == "__main__":
    main()
