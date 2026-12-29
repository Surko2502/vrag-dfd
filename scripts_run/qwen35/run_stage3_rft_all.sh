#!/usr/bin/env bash
set -uo pipefail
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH=/usr/local/bin:$PATH
R5=/root/autodl-tmp/r5_work
PY=/root/autodl-tmp/venv35/bin/python
LOG=/root/autodl-tmp/logs/stage3_rft_chain.log
STATUS=/root/autodl-tmp/logs/stage3_rft_status.txt
echo "[$(date)] stage3 rft chain start" > "$LOG"
rm -f "$STATUS"

# wait for sampling done
while true; do
  if grep -q "RFT_GEN_DONE" /root/autodl-tmp/logs/stage3_rft_gen.log 2>/dev/null; then break; fi
  if ! pgrep -f vllm_rft_gen_stage3.py >/dev/null 2>&1 && ! grep -q "RFT_GEN_DONE" /root/autodl-tmp/logs/stage3_rft_gen.log 2>/dev/null; then
    echo "FAILED_GEN" > "$STATUS"; echo "[$(date)] gen process gone without done" >> "$LOG"; exit 1
  fi
  sleep 30
done
N=$(wc -l < /dev/shm/stage3/rft_candidates.jsonl 2>/dev/null || echo 0)
echo "[$(date)] gen done candidates=$N" >> "$LOG"
if [ "$N" -lt 1500 ]; then echo "FAILED_GEN_COUNT" > "$STATUS"; exit 1; fi

echo "[$(date)] build SFT" >> "$LOG"
$PY -u /root/autodl-tmp/work/build_stage3_rft_sft.py > /root/autodl-tmp/logs/stage3_rft_build.log 2>&1
rc=$?; echo "[$(date)] build rc=$rc" >> "$LOG"
cat /root/autodl-tmp/logs/stage3_rft_build.log >> "$LOG"
if [ $rc -ne 0 ]; then echo "FAILED_BUILD" > "$STATUS"; exit 1; fi
cp /dev/shm/stage3/build_stats.json /root/autodl-tmp/logs/stage3_build_stats.json 2>/dev/null || true

# free shm before training/eval
rm -rf /dev/shm/stage2_ext5_merged
rm -rf /dev/shm/stage2_ext5_out/stage2_qwen35_ext_fcot_5ep/v0-*/checkpoint-1000 \
       /dev/shm/stage2_ext5_out/stage2_qwen35_ext_fcot_5ep/v0-*/checkpoint-2000 \
       /dev/shm/stage2_ext5_out/stage2_qwen35_ext_fcot_5ep/v0-*/checkpoint-3000 \
       /dev/shm/stage2_ext5_out/stage2_qwen35_ext_fcot_5ep/v0-*/checkpoint-4000
echo "[$(date)] shm after cleanup: $(df -h /dev/shm | tail -1)" >> "$LOG"

echo "[$(date)] train start" >> "$LOG"
rm -rf /dev/shm/stage3_rft_out /dev/shm/stage3_rft_merged
cd /root/autodl-tmp/work
ADAPTER=$(ls -d /dev/shm/stage2_ext5_out/stage2_qwen35_ext_fcot_5ep/v0-*/checkpoint-5000 | tail -1)
ADAPTER="$ADAPTER" bash /root/autodl-tmp/work/stage3_rft_ext5_train.sh > /root/autodl-tmp/logs/stage3_rft_train.log 2>&1
rc=$?; echo "[$(date)] train rc=$rc" >> "$LOG"
if [ $rc -ne 0 ]; then tail -30 /root/autodl-tmp/logs/stage3_rft_train.log >> "$LOG"; echo "FAILED_TRAIN" > "$STATUS"; exit 1; fi
ADAPTER=$(ls -d /dev/shm/stage3_rft_out/stage3_rft_qwen35_ext_fcot/v0-*/checkpoint-* 2>/dev/null | sort -V | tail -1)
echo "[$(date)] adapter=$ADAPTER" >> "$LOG"
if [ -z "$ADAPTER" ] || [ ! -f "$ADAPTER/adapter_model.safetensors" ]; then echo "FAILED_NO_ADAPTER" > "$STATUS"; exit 1; fi
echo "TRAIN_DONE $ADAPTER" > "$STATUS"

echo "[$(date)] merge start" >> "$LOG"
cd /root/autodl-tmp/models
$PY -u /root/autodl-tmp/work/merge_stage2_ext5.py "$ADAPTER" /dev/shm/stage3_rft_merged > /root/autodl-tmp/logs/merge_stage3_rft.log 2>&1
rc=$?; echo "[$(date)] merge rc=$rc" >> "$LOG"
if [ $rc -ne 0 ]; then tail -20 /root/autodl-tmp/logs/merge_stage3_rft.log >> "$LOG"; echo "FAILED_MERGE" > "$STATUS"; exit 1; fi

echo "[$(date)] vllm eval start" >> "$LOG"
cd $R5
ln -sf $R5/test_eval_rag_full480_ffpp.jsonl $R5/eval_full480_inputs/test_eval_rag_clip_lora_ffpp.jsonl
for t in cdf_v1 cdf_v2 dfdc wdf; do ln -sf $R5/test_eval_rag_full480_${t}.jsonl $R5/eval_full480_inputs/test_eval_rag_clip_lora_${t}.jsonl; done
$PY -u /root/autodl-tmp/work/vllm_eval_rag.py \
  --model /dev/shm/stage3_rft_merged \
  --inputs eval_full480_inputs/test_eval_rag_clip_lora_ffpp.jsonl eval_full480_inputs/test_eval_rag_clip_lora_cdf_v1.jsonl eval_full480_inputs/test_eval_rag_clip_lora_cdf_v2.jsonl eval_full480_inputs/test_eval_rag_clip_lora_dfdc.jsonl eval_full480_inputs/test_eval_rag_clip_lora_wdf.jsonl \
  --out_dir eval_out --prefix s3rft --max_tokens 2048 --chunk 32 > /root/autodl-tmp/logs/stage3_rft_vllm.log 2>&1
rc=$?; echo "[$(date)] vllm rc=$rc" >> "$LOG"
if [ $rc -ne 0 ]; then tail -30 /root/autodl-tmp/logs/stage3_rft_vllm.log >> "$LOG"; echo "FAILED_VLLM" > "$STATUS"; exit 1; fi

echo "[$(date)] rescore start" >> "$LOG"
PAIRS=""
for t in ffpp cdf_v1 cdf_v2 dfdc wdf; do PAIRS="$PAIRS eval_full480_inputs/test_eval_rag_clip_lora_${t}.jsonl:eval_out/s3rft_${t}.jsonl"; done
$PY -u scripts_run/rescore_rag_pfake.py --model_path /root/autodl-tmp/models/Qwen3.5-2B --adapter_path "$ADAPTER" --system_prompt scripts_run/prompts.txt --pairs $PAIRS > /root/autodl-tmp/logs/rescore_s3rft.log 2>&1
rc=$?; echo "[$(date)] rescore rc=$rc" >> "$LOG"
if [ $rc -ne 0 ]; then tail -30 /root/autodl-tmp/logs/rescore_s3rft.log >> "$LOG"; echo "FAILED_RESCORE" > "$STATUS"; exit 1; fi

echo "[$(date)] metrics start" >> "$LOG"
$PY -u /root/autodl-tmp/work/compute_stage3_rft_metrics.py >> "$LOG" 2>&1
rc=$?; echo "[$(date)] metrics rc=$rc" >> "$LOG"
if [ $rc -ne 0 ]; then echo "FAILED_METRICS" > "$STATUS"; exit 1; fi
cp $R5/logs/stage3_rft_eval_summary.txt /root/autodl-tmp/logs/stage3_rft_final_summary.txt
echo "$ADAPTER" > /root/autodl-tmp/logs/stage3_rft_adapter.txt
echo "DONE" > "$STATUS"
echo "[$(date)] stage3 rft all done" >> "$LOG"
