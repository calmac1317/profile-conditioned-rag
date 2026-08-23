#!/usr/bin/env python3
"""
Full experimental run: 4 conditions x 4 configs x 20 items/condition (5 per
condition x literacy x comorbidity cell) = 320 generations total.

Item selection is capped at MAX_QA_PER_SOURCE_DOC QA pairs per MedQuAD source
document, so a condition's items are spread across documents rather than
concentrated in whichever documents happen to be QA-rich. If a condition
cannot supply a full 20 items under that cap, select_items_by_condition()
WARNs and takes what's available, and the persona pool is sized to match --
the run proceeds unbalanced rather than failing or silently reusing items.

Resumable: every successful row is appended to 03_full_results.csv immediately
(not batched at the end), and on restart, (item_id, config) pairs already
present in that file are skipped -- only missing pairs are (re)run. A
failure is logged to 03_full_run_errors.log with the item_id, config, and
error, and does not stop the run; the pair simply isn't marked complete, so
a restart will retry it.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from personalised_rag.config import (
    SEED,
    CONFIGS,
    FULL_ITEMS_PER_CELL,
    FULL_RESULTS_CSV,
    FULL_RUN_ERROR_LOG,
)
from personalised_rag.personas import generate_personas, save_personas
from personalised_rag.pipeline import build_pipeline
from personalised_rag.evaluate import evaluate_item
from personalised_rag.item_selection import select_items_by_condition, pair_personas_with_items

CSV_COLUMNS = [
    "item_id", "item_key", "source_file",
    "persona_id", "condition", "health_literacy", "comorbidity", "config",
    "retrieval_conditioning", "prompt_conditioning", "question", "answer", "word_count",
    "fkgl", "target_grade", "readability_fit", "signed_deviation", "hit",
    "flesch_reading_ease", "dale_chall", "gunning_fog", "jargon_density",
    "faithfulness", "retrieved_mean_fkgl", "retrieved_median_fkgl", "retrieved_n",
    "retrieved_ids", "seed", "timestamp",
]


def load_completed_pairs() -> set[tuple[int, str]]:
    if not FULL_RESULTS_CSV.exists():
        return set()
    df = pd.read_csv(FULL_RESULTS_CSV)
    return set(zip(df["item_id"].astype(int), df["config"]))


def append_row(row: dict) -> None:
    write_header = not FULL_RESULTS_CSV.exists()
    FULL_RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(FULL_RESULTS_CSV, mode="a", header=write_header, index=False, columns=CSV_COLUMNS)


def log_error(item_id: int, config: str, error: Exception) -> None:
    FULL_RUN_ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    with open(FULL_RUN_ERROR_LOG, "a") as f:
        f.write(f"{ts}\titem_id={item_id}\tconfig={config}\terror={error!r}\n")


def run_one(pipelines: dict, config_name: str, persona: dict, item: dict) -> dict:
    flags = CONFIGS[config_name]
    pipeline = pipelines[config_name]
    question = item["question"]

    result = pipeline.run(question, persona)
    metrics = evaluate_item(
        question=question,
        answer=result["answer"],
        contexts=result["retrieved_contexts"],
        target_grade=persona["target_grade"],
    )
    return {
        "item_id": item["qa_id"],
        "persona_id": persona["persona_id"],
        "condition": persona["condition"],
        "health_literacy": persona["health_literacy"],
        "comorbidity": persona["comorbidities"],
        "config": config_name,
        "retrieval_conditioning": flags["retrieval_conditioning"],
        "prompt_conditioning": flags["prompt_conditioning"],
        "question": question,
        "answer": result["answer"],
        "word_count": metrics["word_count"],
        "fkgl": metrics["fkgl"],
        "target_grade": persona["target_grade"],
        "readability_fit": metrics["readability_fit"],
        "signed_deviation": metrics["signed_deviation"],
        "hit": metrics["hit"],
        "flesch_reading_ease": metrics["flesch_reading_ease"],
        "dale_chall": metrics["dale_chall"],
        "gunning_fog": metrics["gunning_fog"],
        "jargon_density": metrics["jargon_density"],
        "faithfulness": metrics["faithfulness"],
        "retrieved_mean_fkgl": result["retrieved_mean_fkgl"],
        "retrieved_median_fkgl": result["retrieved_median_fkgl"],
        "retrieved_n": result["retrieved_n"],
        "retrieved_ids": ";".join(str(x) for x in result["retrieved_ids"]),
        "item_key": item.get("item_key", ""),  # resample-stable id; cite this, not item_id
        "source_file": item.get("source_file", ""),  # for source-document clustering in the model
        "seed": SEED,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def print_cost_estimate(n_generations: int) -> None:
    # Rough estimate calibrated to the pilot: ~1800 input + ~220 output
    # tokens per generation call, plus RAGAS faithfulness issuing ~2
    # additional gpt-4o-mini calls per item at similar scale.
    est_input_tokens = n_generations * 1800 * 3
    est_output_tokens = n_generations * 220 * 3
    cost = est_input_tokens / 1_000_000 * 0.15 + est_output_tokens / 1_000_000 * 0.60
    print(f"Rough cost estimate for {n_generations} generations (+ RAGAS calls): ~${cost:.2f}")


def main() -> None:
    # Items first: the per-document cap decides how many items each condition
    # can supply, and the persona pool is then sized to match. Doing it the
    # other way round would generate personas no item can be paired with.
    print("Selecting items (cap 3 QA pairs/source document):")
    items_by_condition = select_items_by_condition(FULL_ITEMS_PER_CELL, seed=SEED, run_label="full")
    items_per_condition = {c: len(v) for c, v in items_by_condition.items()}
    personas = generate_personas(
        n_per_cell=FULL_ITEMS_PER_CELL, seed=SEED, items_per_condition=items_per_condition
    )
    pairs = pair_personas_with_items(personas, items_by_condition)
    assert len(pairs) == sum(items_per_condition.values()), "persona/item pairing mismatch"
    # Persist the personas this run actually used. They are deterministic given
    # (seed, items_per_condition), but nothing wrote them to disk before, so
    # personas.json could silently describe a different run than the results
    # beside it -- downstream (script 09's Appendix 4) reads that file and
    # would render personas from a superseded condition set without complaint.
    save_personas(personas)
    total = len(pairs) * len(CONFIGS)
    print(f"Full run: {len(pairs)} (persona, item) pairs x {len(CONFIGS)} configs = {total} generations.")
    print_cost_estimate(total)

    completed = load_completed_pairs()
    if completed:
        print(f"Resuming: {len(completed)} (item_id, config) pairs already completed in {FULL_RESULTS_CSV}, will be skipped.")

    print("Building 4 pipelines (one per config)...")
    pipelines = {name: build_pipeline(**flags) for name, flags in CONFIGS.items()}

    t0 = time.time()
    processed_this_run = 0
    n_failed = 0
    for persona, item in pairs:
        for config_name in CONFIGS:
            item_id = item["qa_id"]
            if (item_id, config_name) in completed:
                continue
            try:
                row = run_one(pipelines, config_name, persona, item)
                append_row(row)
                completed.add((item_id, config_name))
            except Exception as e:
                print(f"  FAILED item_id={item_id} config={config_name}: {e!r}")
                log_error(item_id, config_name, e)
                n_failed += 1
            processed_this_run += 1
            if processed_this_run % 20 == 0:
                print(
                    f"  {len(completed)}/{total} succeeded so far, {n_failed} failed this run "
                    f"({time.time() - t0:.0f}s elapsed)"
                )

    print(
        f"\nDone. {len(completed)}/{total} rows in {FULL_RESULTS_CSV} "
        f"({n_failed} failures logged this run to {FULL_RUN_ERROR_LOG})."
    )

    sanity_check()


def sanity_check() -> None:
    if not FULL_RESULTS_CSV.exists():
        print("No results file to sanity-check.")
        return
    df = pd.read_csv(FULL_RESULTS_CSV)
    print("\n" + "=" * 78)
    print("M1 SANITY CHECK: median retrieved FKGL by config x literacy")
    print("(expect ~3-4 grade separation for C2/C4, near-zero for C1/C3)")
    print("=" * 78)
    print(df.groupby(["config", "health_literacy"])["retrieved_median_fkgl"].median().round(2).unstack())


if __name__ == "__main__":
    main()
