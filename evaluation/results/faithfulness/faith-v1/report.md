# Explanation Faithfulness Evaluation (faith-v1)
> Date: 2027-01-02. Model outputs: Stage3 RFT+GRPO (unseen 4,817) RAG outputs from 5 test sets (2,400 items).
> **IMPORTANT**: No human annotations were produced in this run. `annotations.csv` contains rule-based proxy ratings (`annotator=auto_proxy_v1`); `agreement.json` records `human_inter_annotator_kappa=null`. Use `annotations_human_template.csv` for the required two-human annotation and kappa calculation.
## Sample stratification (160 items, 40 per cell when available)
| Cell | Rubric meaning | n |
|---|---|---:|
| V_ok__R_ok | A 判定正确/RAG正确 | 40 |
| V_ok__R_err | B 判定正确/RAG冲突或错误 | 40 |
| V_err__R_ok | C 判定错误/RAG正确 | 40 |
| V_err__R_err | D 判定错误/RAG冲突或错误 | 40 |

## Automated proxy scores (1-5, higher is better)
| Dimension | Mean | Std | Distribution |
|---|---:|---:|---|
| visual_grounding | 5.000 | 0.000 | {5: 160} |
| rag_citation | 4.131 | 0.338 | {4: 139, 5: 21} |
| conflict_handling | 4.987 | 0.111 | {4: 2, 5: 158} |
| verdict_consistency | 5.000 | 0.000 | {5: 160} |
| hallucination | 5.000 | 0.000 | {5: 160} |

- Verdict-tag consistency rate: 1.0000
- Ref-number citation rate: 0.5125
- Conflict items in sample: 80

## Proxy scores by stratum
| Cell | n | visual | rag_citation | conflict | verdict_cons | hallucination |
|---|---:|---:|---:|---:|---:|---:|
| V_err__R_err | 40 | 5 | 4.175 | 5 | 5 | 5 |
| V_err__R_ok | 40 | 5 | 4.05 | 4.95 | 5 | 5 |
| V_ok__R_err | 40 | 5 | 4.05 | 5 | 5 | 5 |
| V_ok__R_ok | 40 | 5 | 4.25 | 5 | 5 | 5 |

## Typical examples
### correct/correct — sample 0 (wdf)
- label=REAL, verdict=REAL, rag_verdict=REAL, conflict=False
- query: `['/root/autodl-tmp/r5_work/data/external/test/wdf/real/41/3/628.png']`
- output preview:
```
<Preliminary Visual Analysis> The query image is a low-resolution, heavily blurred close-up of a man’s face, likely captured in motion or under suboptimal lighting. Key observations: - The facial contour (jawline and neck transition) appears soft but continuous—no hard edges, halos, or double contours that would suggest splicing. - Skin texture is uniformly smooth, but this is consistent with the overall low resolution and possible motion blur; there is no localized “airbrushing” confined to the face while other regions retain detail. - The mouth is slightly open/pursed, with visible shadowing beneath the lower lip that aligns with a frontal light source. The asymmetry noted in Reference 1 i
```
### correct/correct — sample 1 (ffpp)
- label=REAL, verdict=REAL, rag_verdict=REAL, conflict=False
- query: `['/root/autodl-tmp/VRAG-DFD-train/images/deepfakes_detection_datasets/FaceForensics++/original_sequences/youtube/c23/frames/244/502.png']`
- output preview:
```
<Preliminary Visual Analysis> The image shows a woman in a studio setting, speaking, with a backdrop containing faint text ("Diseases", "Beaut", "Fitne", "Pre") and a right-side graphic overlay reading "Treatment" followed by two lines: "Birth control pills" and "Hormone replacement therapy". The logo "+health.india.com" is visible in the top-right corner of the overlay. Visually inspecting the face: - The mouth is slightly open mid-speech; lips show natural texture, fine lines at the corners, and a defined Cupid’s bow. No excessive blurring or smearing. - Skin around the mouth and cheeks exhibits subtle pores and micro-texture—not unnaturally smooth. - Lighting is consistent: highlights on 
```
### verdict correct / RAG conflict — sample 40 (cdf_v2)
- label=REAL, verdict=REAL, rag_verdict=FAKE, conflict=True
- query: `['/root/autodl-tmp/r5_work/data/external/test/cdf_v2/real/00273/010.png']`
- output preview:
```
<Preliminary Visual Analysis> The image shows a bald man with a wide-open mouth, likely mid-speech. Key visual observations: - Skin texture is visible: fine lines around the eyes (crow’s feet), nasolabial folds, and subtle pores/texture on the cheeks and chin are present and consistent with an older adult. - Lighting is coherent: a soft frontal-left light source creates natural highlights on the left forehead and cheek, and corresponding shadows on the right side of the face and under the nose—no contradictory shadow directions. - Facial structure is anatomically sound: eyes, nose, and mouth are proportionally aligned; no warping, double edges, or asymmetry beyond normal human variation. - M
```
### verdict correct / RAG conflict — sample 41 (ffpp)
- label=REAL, verdict=REAL, rag_verdict=FAKE, conflict=True
- query: `['/root/autodl-tmp/VRAG-DFD-train/images/deepfakes_detection_datasets/FaceForensics++/original_sequences/youtube/c23/frames/962/355.png']`
- output preview:
```
<Preliminary Visual Analysis> The image shows a news anchor in a studio setting, with professional lighting and background graphics ("Pulse Asia Survey", "PulseAsia" logo). The subject’s face exhibits natural skin texture: fine pores, subtle micro-wrinkles around the mouth and eyes, and realistic lip contours with visible vertical striations. The lips have sharp, well-defined edges, and the teeth (visible slightly as she speaks) show clear, discrete shapes without blurring. The jawline transitions smoothly into the neck without unnatural blending artifacts. Lighting is consistent across the face, with coherent shadows and highlights. No evidence of GAN-style smoothing, texture collapse, or b
```
### verdict error / RAG correct — sample 80 (wdf)
- label=REAL, verdict=FAKE, rag_verdict=REAL, conflict=True
- query: `['/root/autodl-tmp/r5_work/data/external/test/wdf/real/3/56/1095.png']`
- output preview:
```
<Preliminary Visual Analysis> The query image shows a close-up of a person’s face with wet, disheveled hair and a slightly open mouth. Several visual anomalies raise suspicion: - The left eye (viewer’s right) appears unnaturally dark and lacks a clear iris/pupil detail; the sclera is barely visible, and the eyelid crease is indistinct—suggestive of generative artifact or poor lighting simulation. - The hair strands near the temple and forehead show inconsistent thickness and blending into the skin; some strands appear to “melt” into the skin without clear occlusion boundaries, a common deepfake splicing artifact. - The lighting is inconsistent: while the nose and forehead show soft highlight
```
### verdict error / RAG correct — sample 81 (dfdc)
- label=REAL, verdict=FAKE, rag_verdict=REAL, conflict=True
- query: `['/root/autodl-tmp/r5_work/data/external/test/dfdc/real/0_REAL_143/0_REAL_143_02.png']`
- output preview:
```
<Preliminary Visual Analysis> The query image shows a close-up of a person’s face under strong blue lighting, likely from a screen or LED source. Several visual anomalies suggest digital manipulation: - The eyes exhibit unnatural reflectance: the pupils and irises lack fine texture and appear overly smooth and uniform, with minimal scleral detail—common in generative artifacts. - The skin surface is unnaturally smooth, especially on the nose and cheeks, with near-total absence of pores or micro-texture, even at this resolution where such details should be partially visible. - There is a subtle but distinct halo-like blur along the jawline and hairline, inconsistent with natural depth-of-fiel
```
### both error — sample 120 (cdf_v2)
- label=FAKE, verdict=REAL, rag_verdict=REAL, conflict=False
- query: `['/root/autodl-tmp/r5_work/data/external/test/cdf_v2/fake/id16_id2_0011/000.png']`
- output preview:
```
<Preliminary Visual Analysis> The image shows a close-up of a man’s face, likely captured in a studio or interview setting. Key visual observations: - Facial structure appears anatomically coherent: eyes are symmetrically placed, nose and mouth align naturally, no warping or asymmetry. - Lighting is consistent: soft frontal lighting with subtle shadows on the left side of the face (e.g., under the left eye, along the left jaw), suggesting a single dominant light source from the right-front—typical of professional video production. - Skin texture is visible but not unnaturally smooth; fine stubble is present on the chin and upper lip, and faint forehead lines are discernible—features consiste
```
### both error — sample 121 (cdf_v1)
- label=FAKE, verdict=REAL, rag_verdict=REAL, conflict=False
- query: `['/root/autodl-tmp/r5_work/data/external/test/cdf_v1/fake/id11_id7_0008/000.png']`
- output preview:
```
<Preliminary Visual Analysis> The query image shows a close-up of a woman’s face with a slightly surprised or engaged expression—eyes looking upward and to the side, mouth gently parted. Key visual observations: - Facial structure appears anatomically coherent: eyes are symmetrically placed, nose bridge aligns with inner canthi, philtrum connects smoothly to upper lip. - Contour transitions (jawline, cheek-to-hair) are soft and natural; no hard edges, halos, or mismatched blur between face and background/hair. - Lighting is consistent: a single light source from upper left creates plausible shadows under the nose, along the left cheek, and beneath the lower lip; highlights on forehead and ri
```

## Notes / how to complete human evaluation
- The rubric (`docs/faithfulness_rubric.md`) requires two independent human annotators on the 160 items, Cohen's kappa on 40-item pilot, arbitration for >1-point disagreements, and proxy-human correlation validation.
- This run provides the complete stratified sample (`sample_160.jsonl`), auto proxy baseline (`annotations.csv`, `auto_scores.jsonl`), blank human templates (`annotations_human_template.csv`), and machine-readable stats (`agreement.json`).
- After human annotation, replace/merge `annotations.csv` with human rows and compute kappa + means using the same dimension names.


## LLM-as-a-Judge 评估结果（Codex GPT-6，修正输入包后，2027-01-02）

> 口径：LLM-as-a-Judge，两套独立 prompt A/B；不是人工标注（human_annotators=0）。此前使用错误 3/6 条 Reference 输入包的 judge 分数已作废，本表为用实际 5 条 Reference GRPO 输入重建后的结果。

| 维度 | Judge A 均值 | Judge B 均值 | A/B 二次加权 κ |
|---|---:|---:|---:|
| visual_grounding | 3.419 | 3.400 | 0.5479 |
| rag_citation | 4.631 | 4.581 | 0.4333 |
| conflict_handling | 3.994 | 4.056 | 0.6157 |
| verdict_consistency | 3.231 | 3.875 | 0.5891 |
| hallucination | 2.700 | 3.219 | 0.5970 |

- A/B 平均维度 κ：**0.5566**
- 完整报告：`llm_judge/llm_judge_report.md`；逐条结果：`llm_judge/llm_judge_A.jsonl`、`llm_judge_B.jsonl`。
- 快速 citation-constrained mitigation 对比见 `mitigation/report.md` / `mitigation/llm_judge_comparison.md`；两轮 judge 未显示出稳定提升。
