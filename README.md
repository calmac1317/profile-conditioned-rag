# Profile-conditioned RAG for patient-facing health information

The code and analysis behind my MSc dissertation (KF7029, Northumbria University).

The study is a 2×2 ablation. Does conditioning a retrieval-augmented pipeline on a
patient profile actually improve how well the generated text matches the reader's
reading level, and if it does, which half of the conditioning is doing the work?

## The four configurations

| Config | Retrieval conditioning | Prompt conditioning |
|---|---|---|
| C1 naive | off | off |
| C2 retrieval only | on | off |
| C3 prompt only | off | on |
| C4 both | on | on |

Retrieval conditioning reranks the candidate passages towards the persona's target
reading grade. Prompt conditioning puts the persona's health literacy and comorbidity
into the generation prompt. Everything is reported from `results/run_2026-08-10b/`:
320 generations over 80 items, 20 per condition, covering chronic kidney disease,
type 2 diabetes, hypothyroidism and hepatitis.

## Setup

Python 3.9.

```
python3 -m venv venv
./venv/bin/pip install -r requirements-lock.txt
cp .env.example .env      # then add your OpenAI key
```

The model choices are pinned in `personalised_rag/config.py`: `text-embedding-3-small`
for embeddings, `gpt-4o-mini` for generation. Temperature is 0 and the seed is 42
everywhere, so a re-run should reproduce, give or take whatever the provider changes
at their end.

## Rebuilding the corpus and index

I've left the full corpus and FAISS index out of the repo — the index alone is 96 MB.
Both rebuild from MedQuAD:

```
git clone https://github.com/abachaa/MedQuAD.git data/MedQuAD
./venv/bin/python3 scripts/00_parse_medquad.py
./venv/bin/python3 scripts/01_build_index.py
```

The study index (`data/faiss_index_study/`) and the study corpus are in the repo, so
you can reproduce the analysis without rebuilding the whole 73 MB corpus first.

## Pipeline

Run these in order. Each writes into `results/run_<RUN_ID>/`, and `RUN_ID` is set in
`personalised_rag/config.py`.

| Script | Produces |
|---|---|
| `01_build_index.py` | FAISS index over the filtered corpus |
| `03_run_full.py` | `03_full_results.csv`, the 320 generations |
| `04_analyse.py` | Inferential statistics and Appendix D |
| `05_generate_reviewer_sample.py` | The 48-item review sample and a blank scoring workbook |
| `06_analyze_reviewer_agreement.py` | Human/automated agreement (see below) |
| `10_supplementary_analyses.py` | Supplementary analyses |
| `11_build_numbers_register.py` | `11_numbers_register.csv` |
| `12_check_numbers.py <file>` | Checks a document's numbers against the register |
| `13`–`16` | Appendix C, Table 1 and Figure 1, and the system and plain-language figures |

Tests are in `tests/`, 45 of them: `./venv/bin/python3 -m pytest tests/ -q`.

One caveat on the register: regenerating it needs `data/medquad_records.jsonl`,
which is one of the large files left out, so rebuild the corpus first if you want
to re-run script 11 yourself. The generated register is committed.

### The numbers register

This one is worth explaining, because it's the part I'd defend hardest.

`11_build_numbers_register.py` re-runs the analysis and writes out every quantity that
appears in the manuscript. Nothing is copied into it from prose. `12_check_numbers.py`
then checks a draft against it, so if a number in the write-up stops tracing back to
the data, the check fails rather than quietly passing. It is the reason I can claim
every figure in the paper is reproducible from what's here.

## What's not in the repo

- `.env` — you supply your own API key. See `.env.example`.
- `venv/` — rebuild it from `requirements-lock.txt`.
- `data/MedQuAD/`, `data/faiss_index/`, `data/medquad_records.jsonl` — the public
  corpus and everything derived from it, rebuildable as above.
- Superseded runs, exploratory diagnostic scripts, the early prototype under
  `systems/`, my dev log and internal audit notes. All kept locally — this repo holds
  the reported pipeline and nothing else, so there's no dead code to wade through.

The clinical reviewer's raw per-item scores are also out. They were given under the
consent obtained for this study, so `data/study/reviewer_R1_scored_pass*.xlsx` and the
merged `06_per_item_agreement.csv` aren't distributed. The aggregate agreement output
is included (`06_human_review_agreement.md` and its stats JSON), and the numbers
register reads those aggregates rather than the raw scores, so it still regenerates.
The one consequence is that `06_analyze_reviewer_agreement.py` can't be re-run from a
clone. The reviewer is only ever referred to as R1.

## Licence

MIT, see `LICENSE`. MedQuAD is licensed separately by its authors.
