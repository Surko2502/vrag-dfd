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
| rag_citation | 4.044 | 0.205 | {4: 153, 5: 7} |
| conflict_handling | 4.975 | 0.249 | {2: 1, 4: 1, 5: 158} |
| verdict_consistency | 5.000 | 0.000 | {5: 160} |
| hallucination | 4.787 | 0.409 | {4: 34, 5: 126} |

- Verdict-tag consistency rate: 1.0000
- Ref-number citation rate: 0.4250
- Conflict items in sample: 80

## Proxy scores by stratum
| Cell | n | visual | rag_citation | conflict | verdict_cons | hallucination |
|---|---:|---:|---:|---:|---:|---:|
| V_err__R_err | 40 | 5 | 4.075 | 5 | 5 | 4.675 |
| V_err__R_ok | 40 | 5 | 4.025 | 4.975 | 5 | 4.875 |
| V_ok__R_err | 40 | 5 | 4.05 | 4.925 | 5 | 4.8 |
| V_ok__R_ok | 40 | 5 | 4.025 | 5 | 5 | 4.8 |

## Typical examples
### correct/correct — sample 0 (wdf)
- label=REAL, verdict=REAL, rag_verdict=REAL, conflict=False
- query: `['/root/autodl-tmp/r5_work/data/external/test/wdf/real/41/1/543.png']`
- output preview:
```
<Preliminary Visual Analysis> The query image is a low-resolution, blurry close-up of a man’s face, likely captured from video. Key observations: - The facial contour (jawline and neck transition) appears soft but not unnaturally blurred; there is no clear hard edge or double contour suggesting a spliced boundary. - Skin texture is uniformly smooth across the visible forehead, cheeks, and chin—however, this is consistent with severe motion blur, low resolution, or compression artifacts rather than artificial smoothing. No localized “airbrushing” (e.g., smooth cheeks but textured forehead) is evident. - The mouth is slightly open, with lips appearing naturally shaped and proportionate; no obv
```
### correct/correct — sample 1 (ffpp)
- label=REAL, verdict=REAL, rag_verdict=REAL, conflict=False
- query: `['/root/autodl-tmp/VRAG-DFD-train/images/deepfakes_detection_datasets/FaceForensics++/original_sequences/youtube/c23/frames/244/322.png']`
- output preview:
```
<Preliminary Visual Analysis> The image shows a woman in a studio setting, speaking with her mouth open mid-sentence. Her facial features are well-defined: the lips show natural texture, fine lines at the corners and along the vermilion border, and a clear Cupid’s bow. The skin around the mouth and nose exhibits realistic micro-texture—no excessive smoothing or plastic-like uniformity. Lighting is consistent across the face: highlights on the forehead, nose bridge, and upper lip; soft shadows under the lower lip and along the jawline, all coherent with a single frontal light source. Hair strands near the temples and neck transition smoothly into the skin without haloing or edge artifacts. Th
```
### verdict correct / RAG conflict — sample 40 (cdf_v2)
- label=FAKE, verdict=FAKE, rag_verdict=REAL, conflict=True
- query: `['/root/autodl-tmp/r5_work/data/external/test/cdf_v2/fake/id13_id10_0008/000.png']`
- output preview:
```
<Preliminary Visual Analysis> The image shows a close-up of a woman’s face with eyes closed and lips slightly parted, as if mid-speech or smiling. Upon close inspection, several subtle but critical anomalies suggest digital manipulation: - The eyelids exhibit an unnaturally smooth, airbrushed texture with no visible fine hairs or skin pores—typical of generative artifacts or post-processing smoothing. - The transition between the lower lip and chin shows a faint but suspicious horizontal line or shadow that does not align with natural lighting or anatomy; it resembles a seam from face blending. - The left ear (visible on the right side of the image) has inconsistent depth: the earring appear
```
### verdict correct / RAG conflict — sample 41 (ffpp)
- label=REAL, verdict=REAL, rag_verdict=FAKE, conflict=True
- query: `['/root/autodl-tmp/VRAG-DFD-train/images/deepfakes_detection_datasets/FaceForensics++/original_sequences/youtube/c23/frames/435/321.png']`
- output preview:
```
<Preliminary Visual Analysis> The image shows a man in a studio setting, wearing a gray suit and white shirt, speaking in front of a backdrop with framed pictures and a screen displaying "PHIMH 2017" and "CÀNH RACE". Visually, the facial features appear natural: skin texture (cheeks, forehead, chin) shows fine pores and subtle imperfections, consistent with high-resolution broadcast footage. The lighting is coherent across the face—highlighting on the left cheek and nose, soft shadows on the right side—matching the studio lighting setup implied by the background illumination. The eyes are sharp: irises show detail, reflections are plausible, eyelashes and eyelid creases are visible. The mout
```
### verdict error / RAG correct — sample 80 (wdf)
- label=FAKE, verdict=REAL, rag_verdict=FAKE, conflict=True
- query: `['/root/autodl-tmp/r5_work/data/external/test/wdf/fake/20/2/87.png']`
- output preview:
```
<Preliminary Visual Analysis> The query image is a low-resolution, slightly blurry close-up of an older man’s face. Key observations: - The eyes show mild blurring, but eyelashes are not entirely absent—some faint dark lines (possibly residual lashes or shadow) are visible near the inner canthi, consistent with natural ocular anatomy under low resolution. - Skin texture is uniformly soft, but this appears attributable to image compression and low resolution rather than unnatural smoothing: pores and fine wrinkles are absent across the entire face and background equally, including the hairline and collar area. - Jawline and chin transition smoothly into the neck and background; no halo, doubl
```
### verdict error / RAG correct — sample 81 (dfdc)
- label=REAL, verdict=FAKE, rag_verdict=REAL, conflict=True
- query: `['/root/autodl-tmp/r5_work/data/external/test/dfdc/real/0_REAL_145/0_REAL_145_04.png']`
- output preview:
```
<Preliminary Visual Analysis> The query image is extremely low-resolution and heavily blurred, with a dominant green-yellow color gradient and no discernible facial features, text, or structural elements. There is no visible face, person, or object that would allow for assessment of anatomical correctness, lighting consistency, or splicing artifacts. The image appears to be either a heavily compressed artifact, a low-quality capture (e.g., from a poor webcam or mobile phone), or an intentionally obfuscated image. Crucially, there are *no* visual cues in the query image that support authenticity—such as facial contours, skin texture, hair strands, or coherent lighting—because the image lacks 
```
### both error — sample 120 (cdf_v1)
- label=FAKE, verdict=REAL, rag_verdict=REAL, conflict=False
- query: `['/root/autodl-tmp/r5_work/data/external/test/cdf_v1/fake/id10_id7_0004/000.png']`
- output preview:
```
<Preliminary Visual Analysis> The image shows a close-up of a woman with dark hair, fair skin, and natural facial features. The lighting appears to be frontal and soft, casting gentle shadows under the nose and lips, consistent with studio or interview lighting. The skin texture is uniformly smooth but not unnaturally so—this is expected given the moderate resolution and possible compression, especially in a video still. The eyes are well-defined, with visible iris detail and natural catchlights. The lips are slightly parted in a relaxed manner, showing no signs of geometric stiffness or over-smoothing. The jawline and hair transition smoothly into the background without hard edges or mismat
```
### both error — sample 121 (cdf_v2)
- label=FAKE, verdict=REAL, rag_verdict=REAL, conflict=False
- query: `['/root/autodl-tmp/r5_work/data/external/test/cdf_v2/fake/id0_id1_0005/000.png']`
- output preview:
```
<Preliminary Visual Analysis> The query image shows a man with a highly expressive facial gesture—lips puckered, eyes tightly squinted, nose scrunched—suggesting an intense emotional or comedic expression. The image is low-resolution and slightly blurry, but key anatomical features appear coherent: the muscle tension around the eyes (crow’s feet), the nasolabial folds, and the lip deformation are spatially consistent with a genuine facial contraction. There are no visible seams, inconsistent lighting gradients, or unnatural skin smoothing that would suggest face-swapping or deepfake synthesis. The jawline transitions smoothly into the neck without edge artifacts. While the resolution limits 
```

## Notes / how to complete human evaluation
- The rubric (`docs/faithfulness_rubric.md`) requires two independent human annotators on the 160 items, Cohen's kappa on 40-item pilot, arbitration for >1-point disagreements, and proxy-human correlation validation.
- This run provides the complete stratified sample (`sample_160.jsonl`), auto proxy baseline (`annotations.csv`, `auto_scores.jsonl`), blank human templates (`annotations_human_template.csv`), and machine-readable stats (`agreement.json`).
- After human annotation, replace/merge `annotations.csv` with human rows and compute kappa + means using the same dimension names.


## LLM-as-a-Judge 评估结果（Codex / 模型记录为 GPT-6，2027-01-02）

> 口径说明：这是 LLM-as-a-judge（两套独立 prompt A/B），不是人工标注；human_annotators=0，人工 Cohen's κ 为 null。

| 维度 | Judge A 均值 | Judge B 均值 | A/B 二次加权 κ | Exact 一致率 | Within-1 一致率 |
|---|---:|---:|---:|---:|---:|
| visual_grounding | 3.406 | 3.462 | 0.6323 | 0.5813 | 0.9750 |
| rag_citation | 1.781 | 1.844 | 0.9218 | 0.9125 | 1.0000 |
| conflict_handling | 3.669 | 3.669 | 0.8404 | 0.8750 | 0.9875 |
| verdict_consistency | 3.087 | 3.056 | 0.8652 | 0.8438 | 1.0000 |
| hallucination | 1.975 | 2.062 | 0.7031 | 0.7875 | 1.0000 |

- 平均维度 κ：**0.7926**
- 与规则自动代理 auto_proxy_v1 的 Spearman 相关（Judge A）：`{"visual_grounding": null, "rag_citation": -0.171, "conflict_handling": 0.0531, "verdict_consistency": null, "hallucination": 0.0306}`
- 完整 LLM judge 报告：`llm_judge/llm_judge_report.md`；逐条结果：`llm_judge/llm_judge_A.jsonl`、`llm_judge_B.jsonl`。
- 仍需注意：LLM judge 是自动评审代理，不等同于人工双标；如需论文级人工效度验证，可抽 20–40 条做人工复核。
