# FAQ / Explanation Faithfulness — LLM-as-a-Judge Report

> **Annotation status: LLM-as-a-judge, NOT human annotation.** `human_annotators=0`; no human Cohen's κ. Inter-judge agreement below is judge–judge agreement.

## Judge A (n=160, models=['GPT-6'])

| Dimension | Mean | Std | Distribution |
|---|---:|---:|---|
| visual_grounding | 3.406 | 0.769 | {1: 1, 2: 17, 3: 66, 4: 68, 5: 8} |
| rag_citation | 1.781 | 0.722 | {1: 59, 2: 80, 3: 19, 4: 1, 5: 1} |
| conflict_handling | 3.669 | 0.722 | {1: 1, 2: 16, 3: 23, 4: 115, 5: 5} |
| verdict_consistency | 3.087 | 0.736 | {1: 4, 2: 25, 3: 84, 4: 47} |
| hallucination | 1.975 | 0.602 | {1: 31, 2: 102, 3: 27} |

### By cell

| Cell | n | visual_grounding | rag_citation | conflict_handling | verdict_consistency | hallucination |
|---|---:|---|---|---|---|---|---|
| V_err__R_err | 40 | 3.55 | 1.725 | 3.55 | 3.325 | 2.175 |
| V_err__R_ok | 40 | 3.225 | 1.85 | 3.875 | 2.75 | 1.875 |
| V_ok__R_err | 40 | 3.2 | 1.675 | 3.6 | 2.875 | 1.725 |
| V_ok__R_ok | 40 | 3.65 | 1.875 | 3.65 | 3.4 | 2.125 |

## Judge B (n=160, models=['GPT-6'])

| Dimension | Mean | Std | Distribution |
|---|---:|---:|---|
| visual_grounding | 3.462 | 0.865 | {1: 2, 2: 19, 3: 57, 4: 67, 5: 15} |
| rag_citation | 1.844 | 0.771 | {1: 58, 2: 72, 3: 28, 4: 1, 5: 1} |
| conflict_handling | 3.669 | 0.705 | {1: 1, 2: 14, 3: 27, 4: 113, 5: 5} |
| verdict_consistency | 3.056 | 0.785 | {1: 7, 2: 24, 3: 82, 4: 47} |
| hallucination | 2.062 | 0.588 | {1: 23, 2: 104, 3: 33} |

### By cell

| Cell | n | visual_grounding | rag_citation | conflict_handling | verdict_consistency | hallucination |
|---|---:|---|---|---|---|---|---|
| V_err__R_err | 40 | 3.65 | 1.775 | 3.475 | 3.35 | 2.225 |
| V_err__R_ok | 40 | 3.25 | 1.925 | 3.85 | 2.675 | 1.925 |
| V_ok__R_err | 40 | 3.175 | 1.675 | 3.7 | 2.775 | 1.9 |
| V_ok__R_ok | 40 | 3.775 | 2 | 3.65 | 3.425 | 2.2 |

## Inter-judge agreement (A vs B, n=160)

| Dimension | Quadratic weighted κ | Exact agreement | Within-1 agreement | Mean abs diff |
|---|---:|---:|---:|---:|
| visual_grounding | 0.6323 | 0.5813 | 0.975 | 0.4437 |
| rag_citation | 0.9218 | 0.9125 | 1.0 | 0.0875 |
| conflict_handling | 0.8404 | 0.875 | 0.9875 | 0.1375 |
| verdict_consistency | 0.8652 | 0.8438 | 1.0 | 0.1562 |
| hallucination | 0.7031 | 0.7875 | 1.0 | 0.2125 |

Mean dimension κ: **0.7926**

## Correlation with rule-based auto_proxy_v1 (Spearman)

| Dimension | Spearman ρ |
|---|---:|
| visual_grounding | None |
| rag_citation | -0.171 |
| conflict_handling | 0.0531 |
| verdict_consistency | None |
| hallucination | 0.0306 |

## Limitations

- LLM judge is an automated proxy, not human annotation; human κ is not available.
- Same-family judges may have self-preference bias; prefer a strong independent multi-modal judge.
- Always inspect judge evidence fields and a small human-validated subset before claiming human-level faithfulness.
