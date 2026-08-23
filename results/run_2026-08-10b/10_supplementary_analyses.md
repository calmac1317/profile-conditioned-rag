# Supplementary Analyses
**Generated file — do not edit by hand.** Produced by `scripts/10_supplementary_analyses.py` from `results/run_2026-08-10b/03_full_results.csv` on 2026-08-23 (RUN_ID=2026-08-10b). Re-run the script to regenerate.

These analyses are reported in the Results chapter but previously had no committed script behind them (identified by the pre-submission verification audit).

## Part A: readability_fit by condition × config × literacy
|                                                         |   n |   mean |   std |   median |
|:--------------------------------------------------------|----:|-------:|------:|---------:|
| ('chronic kidney disease', 'C1_naive', 'high')          |   9 |  2.267 | 1.464 |    2.809 |
| ('chronic kidney disease', 'C1_naive', 'low')           |  10 |  7.937 | 1.451 |    8.035 |
| ('chronic kidney disease', 'C2_retrieval_only', 'high') |  10 |  2.182 | 1.225 |    2.081 |
| ('chronic kidney disease', 'C2_retrieval_only', 'low')  |  10 |  8.219 | 1.527 |    8.323 |
| ('chronic kidney disease', 'C3_prompt_only', 'high')    |  10 |  3.781 | 1.484 |    4.25  |
| ('chronic kidney disease', 'C3_prompt_only', 'low')     |  10 |  0.65  | 0.524 |    0.648 |
| ('chronic kidney disease', 'C4_combined', 'high')       |  10 |  3.789 | 0.922 |    3.681 |
| ('chronic kidney disease', 'C4_combined', 'low')        |  10 |  0.703 | 0.593 |    0.793 |
| ('hepatitis', 'C1_naive', 'high')                       |  10 |  2.483 | 1.591 |    2.434 |
| ('hepatitis', 'C1_naive', 'low')                        |  10 |  7.619 | 1.547 |    7.547 |
| ('hepatitis', 'C2_retrieval_only', 'high')              |   9 |  2.832 | 1.702 |    2.493 |
| ('hepatitis', 'C2_retrieval_only', 'low')               |  10 |  7.462 | 1.555 |    7.182 |
| ('hepatitis', 'C3_prompt_only', 'high')                 |  10 |  3.937 | 1.729 |    3.549 |
| ('hepatitis', 'C3_prompt_only', 'low')                  |  10 |  0.914 | 0.627 |    0.893 |
| ('hepatitis', 'C4_combined', 'high')                    |  10 |  3.618 | 1.723 |    3.48  |
| ('hepatitis', 'C4_combined', 'low')                     |  10 |  0.685 | 0.474 |    0.572 |
| ('hypothyroidism', 'C1_naive', 'high')                  |   9 |  3.283 | 1.914 |    3.361 |
| ('hypothyroidism', 'C1_naive', 'low')                   |  10 |  8.72  | 1.13  |    8.772 |
| ('hypothyroidism', 'C2_retrieval_only', 'high')         |  10 |  2.688 | 1.943 |    3.039 |
| ('hypothyroidism', 'C2_retrieval_only', 'low')          |  10 |  9.298 | 2.067 |    9.426 |
| ('hypothyroidism', 'C3_prompt_only', 'high')            |  10 |  4.573 | 1.243 |    4.449 |
| ('hypothyroidism', 'C3_prompt_only', 'low')             |  10 |  0.942 | 0.65  |    0.898 |
| ('hypothyroidism', 'C4_combined', 'high')               |  10 |  4.271 | 1.436 |    4.341 |
| ('hypothyroidism', 'C4_combined', 'low')                |  10 |  1.132 | 0.868 |    1.021 |
| ('type 2 diabetes', 'C1_naive', 'high')                 |  10 |  2.319 | 1.209 |    2.206 |
| ('type 2 diabetes', 'C1_naive', 'low')                  |  10 |  7.493 | 2.242 |    6.937 |
| ('type 2 diabetes', 'C2_retrieval_only', 'high')        |  10 |  2.401 | 1.461 |    2.433 |
| ('type 2 diabetes', 'C2_retrieval_only', 'low')         |  10 |  7.963 | 1.626 |    7.844 |
| ('type 2 diabetes', 'C3_prompt_only', 'high')           |  10 |  4.075 | 1.632 |    4.029 |
| ('type 2 diabetes', 'C3_prompt_only', 'low')            |  10 |  1.332 | 0.756 |    1.253 |
| ('type 2 diabetes', 'C4_combined', 'high')              |  10 |  4.209 | 1.342 |    3.643 |
| ('type 2 diabetes', 'C4_combined', 'low')               |  10 |  0.758 | 0.768 |    0.521 |

### Part A2: source-document spread per condition
| condition              |   n_items |   n_source_documents |   max_items_from_one_document |   mean_items_per_document |
|:-----------------------|----------:|---------------------:|------------------------------:|--------------------------:|
| chronic kidney disease |        20 |                   13 |                             3 |                      1.54 |
| hepatitis              |        20 |                   10 |                             3 |                      2    |
| hypothyroidism         |        20 |                    8 |                             3 |                      2.5  |
| type 2 diabetes        |        20 |                   13 |                             3 |                      1.54 |

Items drawn from the same source document share retrieved chunks and share that document's reading level, so they are not independent. Per-condition contrasts should be read against the document count, not the item count.

## Part B: M1 retrieval manipulation check
Median FKGL of the passages actually retrieved, by config × literacy. Tests whether retrieval conditioning surfaced easier source material for low-literacy personas.

|                               |   n |   median_of_median_fkgl |   mean_of_median_fkgl |   mean_of_mean_fkgl |   mean_retrieved_n |
|:------------------------------|----:|------------------------:|----------------------:|--------------------:|-------------------:|
| ('C1_naive', 'high')          |  40 |                  10.973 |                10.724 |              10.819 |                  5 |
| ('C1_naive', 'low')           |  40 |                  10.563 |                10.162 |              10.38  |                  5 |
| ('C2_retrieval_only', 'high') |  40 |                  11.359 |                11.338 |              11.257 |                  5 |
| ('C2_retrieval_only', 'low')  |  40 |                   8.719 |                 8.858 |               8.937 |                  5 |
| ('C3_prompt_only', 'high')    |  40 |                  10.973 |                10.724 |              10.819 |                  5 |
| ('C3_prompt_only', 'low')     |  40 |                  10.563 |                10.162 |              10.38  |                  5 |
| ('C4_combined', 'high')       |  40 |                  11.359 |                11.338 |              11.257 |                  5 |
| ('C4_combined', 'low')        |  40 |                   8.719 |                 8.858 |               8.937 |                  5 |

### Part B2: low-minus-high retrieved difficulty per config
| config            |   high |    low |   low_minus_high |
|:------------------|-------:|-------:|-----------------:|
| C1_naive          | 10.973 | 10.563 |           -0.411 |
| C2_retrieval_only | 11.359 |  8.719 |           -2.64  |
| C3_prompt_only    | 10.973 | 10.563 |           -0.411 |
| C4_combined       | 11.359 |  8.719 |           -2.64  |

**Interpretation:** negative values mean low-literacy personas received easier passages, the direction retrieval conditioning intends. Retrieval-conditioned configs (C2_retrieval_only, C4_combined): C2_retrieval_only = -2.640, C4_combined = -2.640. Non-retrieval-conditioned (C1_naive, C3_prompt_only): C1_naive = -0.411, C3_prompt_only = -0.411. A retrieval-conditioned config whose delta is close to the non-conditioned ones is evidence the manipulation did not take hold, which would mean readability_fit differences cannot be attributed to retrieval conditioning.

## Part C: faithfulness by condition × config
|                                                 |   n |   mean |    std |
|:------------------------------------------------|----:|-------:|-------:|
| ('chronic kidney disease', 'C1_naive')          |  20 | 0.9608 | 0.0774 |
| ('chronic kidney disease', 'C2_retrieval_only') |  20 | 0.9905 | 0.0294 |
| ('chronic kidney disease', 'C3_prompt_only')    |  20 | 0.9826 | 0.0432 |
| ('chronic kidney disease', 'C4_combined')       |  20 | 0.9405 | 0.1077 |
| ('hepatitis', 'C1_naive')                       |  20 | 0.9958 | 0.0186 |
| ('hepatitis', 'C2_retrieval_only')              |  20 | 0.9588 | 0.0761 |
| ('hepatitis', 'C3_prompt_only')                 |  20 | 0.934  | 0.0819 |
| ('hepatitis', 'C4_combined')                    |  20 | 0.9554 | 0.0613 |
| ('hypothyroidism', 'C1_naive')                  |  20 | 0.9795 | 0.0661 |
| ('hypothyroidism', 'C2_retrieval_only')         |  20 | 0.9938 | 0.028  |
| ('hypothyroidism', 'C3_prompt_only')            |  20 | 0.9935 | 0.0199 |
| ('hypothyroidism', 'C4_combined')               |  20 | 0.9747 | 0.0569 |
| ('type 2 diabetes', 'C1_naive')                 |  20 | 0.965  | 0.0538 |
| ('type 2 diabetes', 'C2_retrieval_only')        |  20 | 0.9537 | 0.0579 |
| ('type 2 diabetes', 'C3_prompt_only')           |  20 | 0.9656 | 0.0701 |
| ('type 2 diabetes', 'C4_combined')              |  20 | 0.9879 | 0.0251 |

## Part D: human-review sampling allocation

### By condition
| condition              |   n |
|:-----------------------|----:|
| hepatitis              |  15 |
| hypothyroidism         |  13 |
| chronic kidney disease |  11 |
| type 2 diabetes        |   9 |

### By config
| config            |   n |
|:------------------|----:|
| C1_naive          |  11 |
| C2_retrieval_only |  13 |
| C3_prompt_only    |  12 |
| C4_combined       |  12 |

### By literacy
| health_literacy   |   n |
|:------------------|----:|
| high              |  24 |
| low               |  24 |

### By condition × config
| condition              |   C1_naive |   C2_retrieval_only |   C3_prompt_only |   C4_combined |
|:-----------------------|-----------:|--------------------:|-----------------:|--------------:|
| chronic kidney disease |          2 |                   4 |                3 |             2 |
| hepatitis              |          4 |                   4 |                3 |             4 |
| hypothyroidism         |          3 |                   3 |                4 |             3 |
| type 2 diabetes        |          2 |                   2 |                2 |             3 |

### Item repetition within the sample
|   n_distinct_items |   n_rows |   items_appearing_more_than_once |   max_appearances_of_one_item |
|-------------------:|---------:|---------------------------------:|------------------------------:|
|                 39 |       48 |                                8 |                             3 |

Rows exceed distinct items because the sample deliberately includes some items under more than one configuration, which is what allows a reviewer to compare conditioning on identical source content. Those rows are not independent observations for agreement purposes: a reviewer may recall their earlier score for the same question.
