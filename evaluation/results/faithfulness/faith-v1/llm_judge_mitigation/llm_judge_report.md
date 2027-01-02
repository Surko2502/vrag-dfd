# FAQ / Explanation Faithfulness — LLM-as-a-Judge Report

> **Annotation status: LLM-as-a-judge, NOT human annotation.** `human_annotators=0`; no human Cohen's κ. Inter-judge agreement below is judge–judge agreement.

## Judge A (n=160, models=['GPT-6'])

| Dimension | Mean | Std | Distribution |
|---|---:|---:|---|
| visual_grounding | 3.419 | 0.762 | {1: 1, 2: 18, 3: 60, 4: 75, 5: 6} |
| rag_citation | 4.669 | 0.62 | {2: 1, 3: 10, 4: 30, 5: 119} |
| conflict_handling | 4.013 | 0.581 | {2: 1, 3: 23, 4: 109, 5: 27} |
| verdict_consistency | 3.275 | 0.798 | {1: 2, 2: 18, 3: 85, 4: 44, 5: 11} |
| hallucination | 2.731 | 0.892 | {1: 6, 2: 72, 3: 42, 4: 39, 5: 1} |

### By cell

| Cell | n | visual_grounding | rag_citation | conflict_handling | verdict_consistency | hallucination |
|---|---:|---|---|---|---|---|---|
| V_err__R_err | 39 | 3.59 | 4.718 | 4.051 | 3.667 | 3.205 |
| V_err__R_ok | 35 | 3.457 | 4.914 | 4.086 | 2.829 | 2.257 |
| V_ok__R_err | 41 | 3.122 | 4.707 | 3.976 | 3.049 | 2.537 |
| V_ok__R_ok | 45 | 3.511 | 4.4 | 3.956 | 3.489 | 2.867 |

## Judge B (n=160, models=['GPT-6'])

| Dimension | Mean | Std | Distribution |
|---|---:|---:|---|
| visual_grounding | 3.4 | 0.867 | {1: 6, 2: 16, 3: 53, 4: 78, 5: 7} |
| rag_citation | 4.487 | 0.581 | {3: 7, 4: 68, 5: 85} |
| conflict_handling | 4.075 | 0.657 | {2: 1, 3: 26, 4: 93, 5: 40} |
| verdict_consistency | 3.744 | 1.002 | {2: 12, 3: 70, 4: 25, 5: 53} |
| hallucination | 3.075 | 1.022 | {1: 6, 2: 45, 3: 55, 4: 39, 5: 15} |

### By cell

| Cell | n | visual_grounding | rag_citation | conflict_handling | verdict_consistency | hallucination |
|---|---:|---|---|---|---|---|---|
| V_err__R_err | 39 | 3.513 | 4.487 | 4.026 | 4 | 3.103 |
| V_err__R_ok | 35 | 3.314 | 4.486 | 4.171 | 3.229 | 2.771 |
| V_ok__R_err | 41 | 3.293 | 4.537 | 4.146 | 3.659 | 3 |
| V_ok__R_ok | 45 | 3.467 | 4.444 | 3.978 | 4 | 3.356 |

## Inter-judge agreement (A vs B, n=160)

| Dimension | Quadratic weighted κ | Exact agreement | Within-1 agreement | Mean abs diff |
|---|---:|---:|---:|---:|
| visual_grounding | 0.5923 | 0.5687 | 0.9625 | 0.4688 |
| rag_citation | 0.3122 | 0.575 | 0.9688 | 0.4562 |
| conflict_handling | 0.6281 | 0.7688 | 0.9812 | 0.25 |
| verdict_consistency | 0.6673 | 0.5125 | 0.9563 | 0.5312 |
| hallucination | 0.6204 | 0.475 | 0.9375 | 0.5938 |

Mean dimension κ: **0.5641**

## Correlation with rule-based auto_proxy_v1 (Spearman)

| Dimension | Spearman ρ |
|---|---:|
| visual_grounding | None |
| rag_citation | -0.0039 |
| conflict_handling | 0.1022 |
| verdict_consistency | None |
| hallucination | None |

## Limitations

- LLM judge is an automated proxy, not human annotation; human κ is not available.
- Same-family judges may have self-preference bias; prefer a strong independent multi-modal judge.
- Always inspect judge evidence fields and a small human-validated subset before claiming human-level faithfulness.
