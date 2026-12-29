# Stage1 Qwen3.5-2B äº”æµ‹è¯•é›†è¯„ä¼°ç»“æœï¼ˆ2026-12-25ï¼‰

- åŸºåº§ï¼š`Qwen/Qwen3.5-2B`ï¼ˆpost-trainedï¼ŒModelScope ä¸‹è½½ï¼Œ4.3GBï¼‰
- è®­ç»ƒï¼š`datasets/stage1_train_cap8_bal.jsonl`ï¼ˆ8,464 æ¡ï¼Œ1:1ï¼ŒFF++ c23ï¼‰ï¼Œ3 epochï¼Œlr 5e-5ï¼ŒLoRA r128/Î±256 all-linearï¼Œfreeze_vit=falseï¼Œfreeze_aligner=falseï¼Œbs1Ã—GA8ï¼Œmax_pixels=1003520ï¼Œ`enable_thinking=false`
- ç¯å¢ƒï¼š`/root/swift462_venv`ï¼ˆms-swift 4.6.2 + transformers 5.20.2 + peft 0.21.3 + trl 0.29.1ï¼Œtorch 2.7.1+cu128ï¼‰
- è¿è¡Œæ—¶é—´ï¼š6h15mï¼Œ3,174 æ­¥ï¼Œtrain_loss 0.0476ï¼Œtoken_acc 0.9896
- æœ€ç»ˆ adapterï¼š`/root/autodl-tmp/output/stage_1_qwen35/v0-20261225-135936/checkpoint-3174/adapter_model.safetensors`ï¼ˆ713MBï¼‰
- è¯„ä¼°åè®®ï¼šshort-QAï¼ˆ`prompts_stage1.txt` ç³»ç»Ÿæç¤ºï¼›`Verdict: REAL/FAKE`ï¼‰ï¼Œtransformers + PEFT ç›´æ¥åŠ è½½ adapterï¼Œ`enable_thinking=False`ï¼›æ¯é›† 480 å¸§ï¼ˆ240 real / 240 fakeï¼‰

## ç»“æœ

| æ¨¡å‹ | æµ‹è¯•é›† | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-2B é›¶æ ·æœ¬ | FF++ | 0.5292 | 0.1000 | 0.9583 | 0.5996 | 0.6200 |
| **Stage1 Qwen3.5-2B** | **FF++** | **0.9750** | **0.9792** | **0.9708** | **0.9934** | **1.0000** |
| Stage1 v2 (Qwen2.5-VL-3B) | FF++ | 0.9292 | 0.9250 | 0.9333 | 0.9769 | 0.9888 |
| DefakerOne2 | FF++ | 0.9417 | 0.9333 | 0.9500 | 0.9615 | 0.9594 |
| Qwen3.5-2B é›¶æ ·æœ¬ | CDF-v1 | 0.4958 | 0.0292 | 0.9625 | 0.5133 | 0.5013 |
| **Stage1 Qwen3.5-2B** | **CDF-v1** | **0.5854** | **0.7958** | **0.3750** | **0.6759** | **0.6961** |
| Stage1 v2 (3B) | CDF-v1 | 0.5667 | 0.7792 | 0.3542 | 0.6356 | 0.6498 |
| DefakerOne2 | CDF-v1 | 0.9979 | 1.0000 | 0.9958 | 1.0000 | 1.0000 |
| Qwen3.5-2B é›¶æ ·æœ¬ | CDF-v2 | 0.4938 | 0.0500 | 0.9375 | 0.5624 | 0.5600 |
| **Stage1 Qwen3.5-2B** | **CDF-v2** | **0.5896** | **0.6375** | **0.5417** | **0.6412** | **0.6432** |
| Stage1 v2 (3B) | CDF-v2 | 0.5625 | 0.5083 | 0.6167 | 0.5958 | 0.6065 |
| DefakerOne2 | CDF-v2 | 0.9729 | 1.0000 | 0.9458 | 0.9999 | 0.9999 |
| Qwen3.5-2B é›¶æ ·æœ¬ | DFDC | 0.5000 | 1.0000 | 0.0000 | 0.5000 | 0.5000 |
| **Stage1 Qwen3.5-2B** | **DFDC** | **0.6125** | **0.6125** | **0.6125** | **0.7148** | **0.7483** |
| Stage1 v2 (3B) | DFDC | 0.6375 | 0.6625 | 0.6125 | 0.6876 | 0.7795 |
| DefakerOne2 | DFDC | 0.7229 | 0.6750 | 0.7708 | 0.8063 | 0.8594 |
| Qwen3.5-2B é›¶æ ·æœ¬ | WDF | 0.5000 | 0.3417 | 0.6583 | 0.4719 | 0.5043 |
| **Stage1 Qwen3.5-2B** | **WDF** | **0.5667** | **0.7833** | **0.3500** | **0.6278** | **0.6022** |
| Stage1 v2 (3B) | WDF | 0.5813 | 0.7083 | 0.4542 | 0.6886 | 0.6587 |
| DefakerOne2 | WDF | 0.9979 | 0.9958 | 1.0000 | 1.0000 | 1.0000 |
| **Stage1 Qwen3.5-2B** | **Macro(5)** | **0.6658** | **0.7617** | **0.5700** | **0.7306** | **0.7380** |
| Stage1 v2 (3B) | Macro(5) | 0.6554 | 0.7167 | 0.5942 | 0.7169 | 0.7367 |
| DefakerOne2 | Macro(5) | 0.9267 | 0.9208 | 0.9325 | 0.9535 | 0.9637 |

## è§£è¯»

- **FF++ åŒåˆ†å¸ƒæ˜æ˜¾æå‡**ï¼šAcc 0.975ï¼ˆ3B ç‰ˆ 0.929ã€Defaker 0.942ï¼‰ï¼ŒFrame AUC 0.9934ï¼Œ100 ä¸ªè§†é¢‘åˆ†ç»„ä¸‹ Video AUC 1.000ï¼›Qwen3.5-2B çš„æ›´æ–°é¢„è®­ç»ƒçŸ¥è¯† + 2B æ›´å®¹æ˜“æ‹Ÿåˆ FF++ c23 ç‰¹å¾ã€‚
- **å¤–éƒ¨æ³›åŒ–ä»ç„¶å¼±**ï¼šMacro Frame AUC 0.731 ä»…æ¯” 3B ç‰ˆ 0.717 é«˜ 1.4 ptï¼Œè¿œä½äº DefakerOne2 çš„ 0.954ã€‚CDF-v1/WDF ä¾ç„¶ä¸¥é‡å FAKEï¼ˆREAL recall 0.375 / 0.350ï¼‰ï¼›DFDC çš„ Frame AUC 0.715 ç•¥é«˜äº 3B ç‰ˆ 0.688ã€‚è¯´æ˜ç“¶é¢ˆä¸æ˜¯â€œæ¢æˆæ›´æ–°åŸºåº§â€ï¼Œè€Œæ˜¯ Stage1 é…æ–¹ï¼ˆä»… 8.5k cap8_balã€æ—  Albumentations å‹ç¼©/é¢œè‰²å¢å¼ºã€720p æ•´å¸§è®­ç»ƒè€Œå¤–éƒ¨æ˜¯ 224/256 äººè„¸è£å—ï¼‰ã€‚
- ç”Ÿæˆç»“æœå‡ºç° `Verdict: Fake\nuser\nuser\nuser` ä¹‹ç±»çš„å°¾éƒ¨ tokenï¼ˆæ¨¡å‹æ²¡æœ‰åœ¨ç­”æ¡ˆååŠæ—¶åœä½ï¼‰ï¼›verdict è§£æå’Œ P(Fake) è®¡åˆ†ä¸å—å½±å“ï¼ˆé¦– token å¤„å– Real/Fake æ¦‚ç‡ï¼‰ï¼Œä½† Stage2 è®­ç»ƒæ—¶éœ€è¦å…³æ³¨ EOS/æ ¼å¼åˆè§„ã€‚
- Qwen3.5-2B é›¶æ ·æœ¬äº”é›†åŸºæœ¬æ¥è¿‘éšæœºï¼ˆFF++ Frame AUC 0.60ã€DFDC å…¨åˆ¤ FAKEï¼‰ï¼Œè¯´æ˜åˆ¤åˆ«èƒ½åŠ›æ¥è‡ª Stage1 SFT è€ŒéåŸºåº§è‡ªå¸¦ã€‚

## æ–‡ä»¶

- é¢„æµ‹ï¼š`evaluation/results/eval/qwen35_stage1/qwen35_stage1_{ffpp,cdf_v1,cdf_v2,dfdc,wdf}.jsonl`ï¼›é›¶æ ·æœ¬åŸºçº¿åœ¨ `evaluation/results/eval/qwen35_zeroshot/`
- æŒ‡æ ‡ï¼š`evaluation/results/metrics/qwen35_stage1_metrics.json`
- è„šæœ¬ï¼š`scripts_run/stage_1_qwen35.sh`ã€`scripts_run/eval_qwen35_shortqa.py`

---

## ²¹³ä£ºÈ«Á¿ 85k + Albumentations 1:1 Æ½ºâ°æ£¨2026-12-26£©
- Êı¾İ£º85,131 Ö¡È«Á¿²¹Ç¿£¨37,792 ÔÆÅÌÒÑÓĞ + 47,339 ´Ó FF++ C23 zip ÖØ³é£©£¬Albumentations HFlip(p=.5)/ImageCompression(30-95,p=.6)/HSV(p=.5)£»´Ó 85k ÖĞ³éÈ«²¿ 16,920 real + Ëæ»ú 16,920 fake = **33,840 Ìõ 1:1**
- ÑµÁ·£ºQwen3.5-2B£¬LoRA r128/¦Á256£¬1 epoch£¨4,230 ²½£©£¬lr 5e-5£¬bs1¡ÁGA8£¬max_pixels=1003520£»ÓÃÊ± 4h38m£¬train_loss 0.0582
- È¨ÖØ£º`/dev/shm/stage1_full_out/stage1_qwen35_full85k_aug_bal/v0-20261226-114032/checkpoint-4230`£¨713MB£¬ÉĞÎ´¿½µ½³Ö¾ÃÅÌ£©

| Ä£ĞÍ | ²âÊÔ¼¯ | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC |
|---|---|---:|---:|---:|---:|---:|
| Stage1 Qwen3.5-2B full85k+aug bal | ffpp | 0.9563 | 0.9667 | 0.9458 | 0.9907 | 0.9950 |
| Stage1 Qwen3.5-2B full85k+aug bal | cdf_v1 | 0.5667 | 0.8292 | 0.3042 | 0.6587 | 0.6698 |
| Stage1 Qwen3.5-2B full85k+aug bal | cdf_v2 | 0.5958 | 0.6083 | 0.5833 | 0.6358 | 0.6488 |
| Stage1 Qwen3.5-2B full85k+aug bal | dfdc | 0.6500 | 0.7708 | 0.5292 | 0.7292 | 0.8003 |
| Stage1 Qwen3.5-2B full85k+aug bal | wdf | 0.6062 | 0.9042 | 0.3083 | 0.6744 | 0.7152 |
| **Stage1 Qwen3.5-2B full85k+aug bal** | **Macro(5)** | **0.6750** | **0.8158** | **0.5342** | **0.7378** | **0.7658** |
| Stage1 Qwen3.5-2B cap8_bal (v1) | ffpp | 0.9750 | 0.9792 | 0.9708 | 0.9934 | 1.0000 |
| Stage1 Qwen3.5-2B cap8_bal (v1) | cdf_v1 | 0.5854 | 0.7958 | 0.3750 | 0.6759 | 0.6961 |
| Stage1 Qwen3.5-2B cap8_bal (v1) | cdf_v2 | 0.5896 | 0.6375 | 0.5417 | 0.6412 | 0.6432 |
| Stage1 Qwen3.5-2B cap8_bal (v1) | dfdc | 0.6125 | 0.6125 | 0.6125 | 0.7148 | 0.7483 |
| Stage1 Qwen3.5-2B cap8_bal (v1) | wdf | 0.5667 | 0.7833 | 0.3500 | 0.6278 | 0.6022 |
| **Stage1 Qwen3.5-2B cap8_bal (v1)** | **Macro(5)** | **0.6658** | **0.7617** | **0.5700** | **0.7306** | **0.7380** |

- Óë cap8_bal °æ±È£ºFF++ ÂÔ½µ£¨Acc .975¡ú.956£¬Frame AUC .993¡ú.991£©£¬µ« DFDC£¨Acc .613¡ú.650£¬Video AUC .748¡ú.800£©Óë WDF£¨Acc .567¡ú.606£¬Video AUC .602¡ú.715£©ÌáÉı£¬Macro Acc .6658¡ú.6750¡¢Macro Video AUC .7380¡ú.7658£»CDF-v1 ÈÔÆ« FAKE£¨REAL recall .304£©¡£ÈÔÔ¶µÍÓÚ DefakerOne2£¨Macro Acc .9267 / Video AUC .9637£©¡£
- Áí£ºÍ¬Êı¾İ 1:4 ×ÔÈ»·Ö²¼°æ£¨È« 85k¡¢1 epoch£©·¢Éú¶àÊıÀàÌ®Ëõ£¬FF++ 480/480 È«ÅĞ FAKE£¨Acc .50, Frame AUC .488£©£¬ÒÑÍ£Íâ²¿ÆÀ¹À¡£

---

## ²¹³ä£ºÈ«Á¿ 85k + Albumentations + ²Ã¿éÊÓ½Ç£¨ĞøÑµ×Ô 1:1 Æ½ºâ°æ adapter£¬2026-12-26£©
- Æğµã£ºfull85k+aug 1:1 `checkpoint-4230` adapter£»Êı¾İ£º33,840 Ìõ 1:1 Æ½ºâ¼¯£¬50% ²Ã¿éÊÓ½Ç£¨ÖĞĞÄ²Ã¿é¶Ì±ß 20¨C42%¡¢Ëõ·Åµ½ 224/256¡¢HFlip+ImageCompression(30-95)+HSV£©+ 50% È«Ö¡ÔöÇ¿ÊÓ½Ç
- ÑµÁ·£ºQwen3.5-2B£¬LoRA r128/¦Á256£¬1 epoch£¨4,230 ²½£©£¬lr **2e-5**£¬bs1¡ÁGA8£¬max_pixels=1003520£»ÓÃÊ± 4h43m£¬train_loss 0.0492
- È¨ÖØ£º`/dev/shm/stage1_full_out/stage1_qwen35_full85k_aug_bal_crop_cont/v0-20261226-174618/checkpoint-4230`

| Ä£ĞÍ | ²âÊÔ¼¯ | Acc | FAKE recall | REAL recall | Frame AUC | Video AUC |
|---|---|---:|---:|---:|---:|---:|
| Stage1 Qwen3.5-2B full85k+aug+²Ã¿é(ĞøÑµ) | ffpp | 0.9729 | 0.9708 | 0.9750 | 0.9970 | 1.0000 |
| Stage1 Qwen3.5-2B full85k+aug+²Ã¿é(ĞøÑµ) | cdf_v1 | 0.6271 | 0.7833 | 0.4708 | 0.7212 | 0.7445 |
| Stage1 Qwen3.5-2B full85k+aug+²Ã¿é(ĞøÑµ) | cdf_v2 | 0.6021 | 0.4542 | 0.7500 | 0.6932 | 0.6964 |
| Stage1 Qwen3.5-2B full85k+aug+²Ã¿é(ĞøÑµ) | dfdc | 0.6438 | 0.4250 | 0.8625 | 0.7618 | 0.8368 |
| Stage1 Qwen3.5-2B full85k+aug+²Ã¿é(ĞøÑµ) | wdf | 0.5979 | 0.5583 | 0.6375 | 0.6566 | 0.6543 |
| **Stage1 Qwen3.5-2B full85k+aug+²Ã¿é(ĞøÑµ)** | **Macro(5)** | **0.6887** | **0.6383** | **0.7392** | **0.7660** | **0.7864** |

- ÓëÎŞ²Ã¿é 1:1 °æ±È£ºFF++ »ØÉı£¨Acc .956¡ú.973£¬Frame AUC .991¡ú.997£©£¬CDF-v1£¨Acc .567¡ú.627£¬Frame AUC .659¡ú.721£©¡¢CDF-v2£¨Frame AUC .636¡ú.693£©¡¢DFDC£¨Frame AUC .729¡ú.762£¬Video AUC .800¡ú.837£©ÌáÉı£»WDF µÄ Video AUC ÏÂ½µ£¨.715¡ú.654£©£¬µ« REAL recall ´Ó .308¡ú.638£¬ÕûÌåÆ«ÖÃ¸üÆ½ºâ¡£Macro Acc .6750¡ú.6887¡¢Frame AUC .7378¡ú.7660¡¢Video AUC .7658¡ú.7864£¬Îªµ±Ç°×ÔÑµ Stage1 ×îºÃ£»ÈÔµÍÓÚ DefakerOne2£¨Macro Acc .9267 / Video AUC .9637£©¡£
