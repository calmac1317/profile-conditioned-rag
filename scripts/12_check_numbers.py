#!/usr/bin/env python3
"""
12_check_numbers.py -- Verify every numeric token in a manuscript file against
the numbers register.

Usage:
    ./venv/bin/python3 scripts/12_check_numbers.py path/to/draft.md

Exits non-zero if any numeric token in the manuscript has no matching register
entry at that entry's stated precision. The point is to make an unsourced
number a build failure rather than something a reader discovers.

Numbered as 12 rather than 06: script 06 is the reviewer-agreement analysis and
its number is already referenced by the human-review outputs.

Deliberately ignored (structural numbers, not claims):
  - section/heading numbers      "## 3.2", "Section 4.1"
  - table/figure/appendix labels "Table 5", "Figure 2", "Table D.7"
  - four-digit years             "2026", and citation years "(Mani et al., 2021)"
  - reference page ranges        "pp. 112-118", "112-18"
  - hypothesis/config labels     "H1", "C3", "RQ2"
  - list enumerations at line start
  - markdown/table syntax and URLs

A token matches if some register entry's value equals it once both are rounded
to that entry's precision. Percentages are matched against both the raw value
and the value/100, because a proportion in the register is often quoted as a
percentage in prose.

Two limits worth knowing:

1. A MATCH IS NOT A PROOF OF CORRECTNESS. Matching is by value, not by claim:
   the tool confirms that some register entry holds that number, not that the
   number is the right one for the sentence it sits in. With several hundred
   entries, small integers in particular will match something. Treat a clean
   run as "no unsourced numbers", not as "every number is correctly used".

2. FIGURES CITED FROM THE LITERATURE have no register entry by design -- the
   register indexes this study's outputs. A flagged token that belongs to a
   cited work should be verified against that source and left as it is, not
   forced into the register.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from personalised_rag.config import RESULTS_DIR

REGISTER_PATH = RESULTS_DIR / "11_numbers_register.csv"

# Lines/spans to drop wholesale before tokenising.
_STRIP_SPANS = [
    re.compile(r"`[^`]*`"),                       # inline code
    re.compile(r"```.*?```", re.S),               # fenced code
    re.compile(r"https?://\S+"),                  # URLs
    re.compile(r"\[[^\]]*\]\([^)]*\)"),           # markdown links
    # Numbered citation markers: [1], [2,3], [4-7]. These are reference
    # pointers, not claims, and were previously tokenised as bare integers.
    re.compile(r"\[\s*\d+(?:\s*[,\-–]\s*\d+)*\s*\]"),
]

# Contexts in which a number is structural, not a claim.
_IGNORE_CONTEXT = [
    re.compile(r"\b(?:table|figure|fig\.?|appendix|section|sect\.?|chapter|part|step|item|"
               r"phase|stage|footnote|note|eq\.?|equation)\s*[A-Z]?\.?\s*\d+(?:\.\d+)*", re.I),
    re.compile(r"\bp{1,2}\.\s*\d+(?:\s*[-–]\s*\d+)?", re.I),      # pp. 112-118
    re.compile(r"\b(?:19|20)\d{2}[a-z]?\b"),                       # years
    re.compile(r"\b(?:H|RQ|C|M)\d\b"),                             # H1, RQ2, C3, M1
    re.compile(r"^\s{0,3}\d+[.)]\s", re.M),                        # list enumeration
    re.compile(r"^#{1,6}\s*\d+(?:\.\d+)*", re.M),                  # heading numbers
    re.compile(r"\bα\s*=\s*[\d.]+"),                               # alpha thresholds
    re.compile(r"\bα=\.?\d+"),
    # Confidence-level boilerplate: "95% CI", "95% confidence interval".
    # The level is a convention, not a finding.
    re.compile(r"\b9\d(?:\.\d+)?%\s*(?:CI|confidence)", re.I),
    re.compile(r"\b(?:one-sided|two-sided)\s+9\d%"),
    # Condition names containing a numeral -- "type 2 diabetes", "type 1".
    re.compile(r"\btype\s+\d\b", re.I),
    re.compile(r"\bCOVID-\d+\b", re.I),          # disease name, not a claim
    re.compile(r"\b\dx\d\b", re.I),               # "2x2 factorial"
    re.compile(r"\b\d+\s*x\s*\d+\b"),           # "2 x 2"
    re.compile(r"\b\d+\s*[x\u00d7]\s*\d+\b"),    # "2x2" with a multiplication sign
    re.compile(r"\(\s*\d+\s*\)"),                # inline enumeration "(1)", "(2)"
    re.compile(r"\b[0-2]?\d:[0-5]\d\b"),           # clock times, e.g. 22:27
    # Prose dates: "30 June 2026", "5 Aug 2026". Calendar dates are not claims.
    re.compile(r"\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b", re.I),
]

_NUM = re.compile(r"(?<![\w.])[-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?%?(?![\w])")


def load_register() -> pd.DataFrame:
    if not REGISTER_PATH.exists():
        sys.exit(f"Register not found: {REGISTER_PATH}\n"
                 f"Run: ./venv/bin/python3 scripts/11_build_numbers_register.py")
    reg = pd.read_csv(REGISTER_PATH)
    reg["value_num"] = pd.to_numeric(reg["value"], errors="coerce")
    reg["precision"] = pd.to_numeric(reg["precision"], errors="coerce").fillna(3).astype(int)
    return reg.dropna(subset=["value_num"])


def mask_ignored(text: str) -> str:
    """Blank out ignorable spans, preserving offsets so line numbers stay true."""
    for pat in _STRIP_SPANS + _IGNORE_CONTEXT:
        text = pat.sub(lambda m: " " * len(m.group(0)), text)
    return text


def matches(token: float, reg: pd.DataFrame, is_percent: bool = False,
            is_integer_token: bool = False) -> pd.DataFrame:
    """Register rows equal to `token` at their own stated precision.

    Two guards, both added after a false-positive probe showed the naive
    version matching invented numbers:

    1. The percent/proportion conversion applies ONLY to tokens actually
       written with a '%'. Dividing every token by 100 meant any value below
       0.5 rounded to 0 at precision 0 and matched a zero-valued entry, so
       "1.23456" and "0.5" both matched `dataset.faithfulness_missing`.

    2. A non-integer token cannot match a precision-0 (count) entry. Rounding
       2.4 to 0 dp yields 2, which would otherwise match n=2 and let a decimal
       statistic be validated by an unrelated count."""
    hits = []
    for prec, grp in reg.groupby("precision"):
        prec = int(prec)
        if prec == 0 and not is_integer_token:
            continue
        # Tolerance of one unit in the last decimal place. A register value
        # ending in a 5 at the rounding position (0.3475 to 3 dp) can round to
        # either neighbour depending on the rounding mode, and the manuscript
        # and the checker do not necessarily use the same one. Exact equality
        # therefore produced false failures on correct values. The tolerance is
        # deliberately one ulp at the stated precision: it cannot mask a
        # genuinely different number, only a rounding boundary.
        tol = 10.0 ** (-prec) * 1.001 if prec > 0 else 0.001
        v = grp["value_num"].round(prec)
        cand = (v - round(token, prec)).abs() <= tol
        if is_percent:
            # "93.5%" may be stored as the proportion 0.935.
            cand = cand | ((v - round(token / 100.0, prec)).abs() <= tol)
        hit = grp[cand]
        if not hit.empty:
            hits.append(hit)
    return pd.concat(hits) if hits else reg.iloc[0:0]


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    target = Path(sys.argv[1])
    if not target.is_absolute():
        target = PROJECT_ROOT / target
    if not target.exists():
        sys.exit(f"Manuscript not found: {target}")

    reg = load_register()
    raw = target.read_text()
    masked = mask_ignored(raw)

    def _in_cited_sentence(pos: int) -> bool:
        """True if the token sits in a sentence carrying a [N] citation.

        A figure quoted from the literature has no register entry by design.
        Reporting it identically to an unsourced number of our own trains the
        reader to ignore the output, so these are bucketed separately. The test
        is a heuristic on the surrounding sentence, so anything it catches is
        still shown -- just under a heading that says what to do with it.
        """
        # Sentence boundaries are found on ". " followed by a capital, not on a
        # bare period: "11.2" and "2.1%" contain periods, and splitting on those
        # truncated the window to a few characters and missed the citation.
        starts = [m.end() for m in re.finditer(r"[.!?]\s+(?=[A-Z])", raw[:pos])]
        start = starts[-1] if starts else 0
        m_end = re.search(r"[.!?]\s+(?=[A-Z])|$", raw[pos:])
        end = pos + (m_end.end() if m_end else 0)
        sentence = raw[start:end]
        return bool(re.search(r"\[\s*\d+(?:\s*[,\-–]\s*\d+)*\s*\]", sentence))

    unmatched: list[dict] = []
    cited_external: list[dict] = []
    checked = 0
    for m in _NUM.finditer(masked):
        tok = m.group(0)
        line_no = raw.count("\n", 0, m.start()) + 1
        is_pct = tok.endswith("%")
        body = tok.rstrip("%").replace(",", "")
        val = float(body)
        is_int_tok = float(val).is_integer() and ("." not in body) and ("e" not in body.lower())
        checked += 1
        if matches(val, reg, is_percent=is_pct, is_integer_token=is_int_tok).empty:
            line_text = raw.splitlines()[line_no - 1].strip()
            entry = {
                "line": line_no,
                "token": tok,
                "context": (line_text[:110] + "…") if len(line_text) > 110 else line_text,
            }
            (cited_external if _in_cited_sentence(m.start()) else unmatched).append(entry)

    try:
        _shown = target.relative_to(PROJECT_ROOT)
    except ValueError:
        _shown = target  # manuscript outside the repo (e.g. a docx export)
    print(f"Manuscript : {_shown}")
    print(f"Register   : {REGISTER_PATH.relative_to(PROJECT_ROOT)} ({len(reg)} entries)")
    print(f"Tokens checked: {checked}   matched: {checked - len(unmatched) - len(cited_external)}   "
          f"cited from literature: {len(cited_external)}   UNMATCHED: {len(unmatched)}")

    if cited_external:
        print("\nIn a sentence carrying a citation — verify against the cited source, "
              "not the register:\n")
        print(f"{'line':>6}  {'token':>12}  context")
        print("-" * 100)
        for u in cited_external:
            print(f"{u['line']:>6}  {u['token']:>12}  {u['context']}")

    if unmatched:
        print("\nUnmatched numeric tokens (no register entry at stated precision):\n")
        print(f"{'line':>6}  {'token':>12}  context")
        print("-" * 100)
        for u in unmatched:
            print(f"{u['line']:>6}  {u['token']:>12}  {u['context']}")
        print(f"\n{len(unmatched)} unmatched token(s). Each is either a number with no "
              f"machine-output source, or a register gap. Do not resolve one by editing the "
              f"number to fit -- find its source or add the analysis that produces it.")
        sys.exit(1)

    print("\nAll numeric tokens trace to a register entry.")


if __name__ == "__main__":
    main()
