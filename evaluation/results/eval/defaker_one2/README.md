# DefakerOne2 (release) on FF++ 20-source / 480-frame test

- Date: 2026-12-24
- Model: `DanceText/DefakerOne2` → `qcf568/DefakerOne2` `release/model.safetensors`
  (sha256 `9bab60b098f7a6e4e6b85217c9ce571d8912dcb7d8099de2535c90a208eff539`, 4,426,558,864 bytes, Apache-2.0)
- Prompt: fixed official prompt `Is this image real or fake? Answer only Real or Fake` (single-token Real/Fake, no CoT, no RAG)
- Input: `/root/autodl-tmp/VRAG-DFD-train/datasets/test_eval_stage1.jsonl` (480 frames; 240 real / 240 fake, 40 video ids, 20 sources; same as local `data/test.json`)
- Env: new venv `/root/autodl-tmp/defaker_venv` (`--system-site-packages` over conda `vrag`), transformers 5.20.2, torch 2.7.1+cu128, GPU RTX 4090
  - Note: torchaudio in `vrag` is cu126-incompatible with torch cu128; venv shadows `torchaudio` with a stub (not used for image-only inference).
- Scoring: `p_fake` from first-token top-20 logprobs, normalized over Real/Fake-containing tokens (same rule as official `logprob2score.py`)
- Runtime: 480 images in 102 s (0.21 s/img, batch 1)

## Results

| Metric | Value |
|---|---:|
| Acc | 0.9417 |
| FAKE recall | 0.9333 |
| REAL recall | 0.9500 |
| Frame AUC (p_fake) | 0.9615 |
| Video AUC (40 videos, mean p_fake) | 0.9575 |
| Video Acc (hard) | 0.9750 |

Per category Acc: Deepfakes 1.0000 (0/60 err), Face2Face 0.9833 (1/60), FaceSwap 1.0000 (0/60), NeuralTextures 0.7500 (15/60), Real 0.9500 (12/240).
Errors: 28 total (16 FAKE→REAL, 12 REAL→FAKE).

## Caveats

- Same-distribution FF++ result; DefakerOne2's 50M heterogeneous training corpus may include FF++ training sources, so this is NOT a clean cross-dataset benchmark.
- Protocol differs from our Stage1/VRAG runs (single-token Real/Fake, no reasoning chain, no RAG); do not compare as same protocol.
- For reference, local Stage1 v2 (Qwen2.5-VL-3B, FF++ cap8 1:1, 3 ep): short-QA Acc 0.933 / frame AUC 0.933 / video AUC 0.980.
