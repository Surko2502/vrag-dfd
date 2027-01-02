# FAQ / Explanation Faithfulness — LLM-as-a-Judge Report

> **Annotation status: LLM-as-a-judge, NOT human annotation.** `human_annotators=0`; no human Cohen's κ. Inter-judge agreement below is judge–judge agreement.

## Judge A (n=160, models=['GPT-6'])

| Dimension | Mean | Std | Distribution |
|---|---:|---:|---|
| visual_grounding | 3.419 | 0.794 | {1: 1, 2: 20, 3: 58, 4: 73, 5: 8} |
| rag_citation | 4.631 | 0.695 | {2: 1, 3: 17, 4: 22, 5: 120} |
| conflict_handling | 3.994 | 0.647 | {2: 2, 3: 28, 4: 99, 5: 31} |
| verdict_consistency | 3.231 | 0.8 | {1: 2, 2: 22, 3: 82, 4: 45, 5: 9} |
| hallucination | 2.7 | 0.907 | {1: 7, 2: 76, 3: 35, 4: 42} |

### By cell

| Cell | n | visual_grounding | rag_citation | conflict_handling | verdict_consistency | hallucination |
|---|---:|---|---|---|---|---|---|
| V_err__R_err | 40 | 3.55 | 4.775 | 3.95 | 3.425 | 3.075 |
| V_err__R_ok | 40 | 3.35 | 4.85 | 4.1 | 2.875 | 2.375 |
| V_ok__R_err | 40 | 3.075 | 4.75 | 3.925 | 2.975 | 2.35 |
| V_ok__R_ok | 40 | 3.7 | 4.15 | 4 | 3.65 | 3 |

## Judge B (n=160, models=['GPT-6'])

| Dimension | Mean | Std | Distribution |
|---|---:|---:|---|
| visual_grounding | 3.4 | 0.875 | {1: 4, 2: 19, 3: 57, 4: 69, 5: 11} |
| rag_citation | 4.581 | 0.575 | {3: 7, 4: 53, 5: 100} |
| conflict_handling | 4.056 | 0.625 | {2: 1, 3: 24, 4: 100, 5: 35} |
| verdict_consistency | 3.875 | 1.029 | {1: 1, 2: 11, 3: 57, 4: 29, 5: 62} |
| hallucination | 3.219 | 0.985 | {1: 5, 2: 34, 3: 57, 4: 49, 5: 15} |

### By cell

| Cell | n | visual_grounding | rag_citation | conflict_handling | verdict_consistency | hallucination |
|---|---:|---|---|---|---|---|---|
| V_err__R_err | 40 | 3.55 | 4.65 | 3.975 | 4.15 | 3.5 |
| V_err__R_ok | 40 | 3.3 | 4.6 | 4.3 | 3.475 | 3.125 |
| V_ok__R_err | 40 | 3.25 | 4.625 | 4.175 | 3.75 | 3.025 |
| V_ok__R_ok | 40 | 3.5 | 4.45 | 3.775 | 4.125 | 3.225 |

## Inter-judge agreement (A vs B, n=160)

| Dimension | Quadratic weighted κ | Exact agreement | Within-1 agreement | Mean abs diff |
|---|---:|---:|---:|---:|
| visual_grounding | 0.5479 | 0.5687 | 0.9437 | 0.4938 |
| rag_citation | 0.4333 | 0.6875 | 0.95 | 0.3625 |
| conflict_handling | 0.6157 | 0.7438 | 0.9812 | 0.275 |
| verdict_consistency | 0.5891 | 0.425 | 0.9125 | 0.6687 |
| hallucination | 0.597 | 0.4437 | 0.9187 | 0.6438 |

Mean dimension κ: **0.5566**

## Correlation with rule-based auto_proxy_v1 (Spearman)

| Dimension | Spearman ρ |
|---|---:|
| visual_grounding | None |
| rag_citation | -0.0492 |
| conflict_handling | -0.09 |
| verdict_consistency | None |
| hallucination | None |

## Limitations

- LLM judge is an automated proxy, not human annotation; human κ is not available.
- Same-family judges may have self-preference bias; prefer a strong independent multi-modal judge.
- Always inspect judge evidence fields and a small human-validated subset before claiming human-level faithfulness.
