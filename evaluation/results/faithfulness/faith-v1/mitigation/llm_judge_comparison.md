# LLM-judge Baseline vs Mitigation Comparison

## Judge A (n=160)

| Dimension | Baseline | Mitigation | Δ | Improved / Worse / Same |
|---|---:|---:|---:|---|
| visual_grounding | 3.419 | 3.419 | +0.000 | 17 / 17 / 126 |
| rag_citation | 4.631 | 4.669 | +0.037 | 21 / 14 / 125 |
| conflict_handling | 3.994 | 4.013 | +0.019 | 23 / 23 / 114 |
| verdict_consistency | 3.231 | 3.275 | +0.044 | 23 / 18 / 119 |
| hallucination | 2.7 | 2.731 | +0.031 | 34 / 27 / 99 |

## Judge B (n=160)

| Dimension | Baseline | Mitigation | Δ | Improved / Worse / Same |
|---|---:|---:|---:|---|
| visual_grounding | 3.4 | 3.4 | +0.000 | 20 / 23 / 117 |
| rag_citation | 4.581 | 4.487 | -0.094 | 13 / 26 / 121 |
| conflict_handling | 4.056 | 4.075 | +0.019 | 24 / 21 / 115 |
| verdict_consistency | 3.875 | 3.744 | -0.131 | 11 / 29 / 120 |
| hallucination | 3.219 | 3.075 | -0.144 | 26 / 40 / 94 |

