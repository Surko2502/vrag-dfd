#!/usr/bin/env bash
set -uo pipefail
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH=/usr/local/bin:$PATH
R5=/root/autodl-tmp/r5_work
PY=/root/autodl-tmp/venv35/bin/python
LOG=/root/autodl-tmp/logs/stage2_ext5_chain.log
STATUS=/root/autodl-tmp/logs/stage2_ext5_status.txt
echo "[$(date)] stage2 ext5 chain start" > "$LOG"
rm -f "$STATUS"
rm -rf /dev/shm/stage2_ext5_out /dev/shm/stage2_ext5_merged
ADAPTER0=/dev/shm/stage2_mixed_out/stage2_qwen35_mixed_qwen3vlplus_fcot/v0-20261228-231737/checkpoint-17376
if [ ! -f "$ADAPTER0/adapter_model.safetensors" ]; then echo "FAILED_NO_INIT" > "$STATUS"; exit 1; fi

echo "[$(date)] train start" >> "$LOG"
cd /root/autodl-tmp/work
ADAPTER="$ADAPTER0" bash /root/autodl-tmp/work/stage2_ext5_train.sh > /root/autodl-tmp/logs/stage2_ext5_train.log 2>&1
rc=$?
echo "[$(date)] train rc=$rc" >> "$LOG"
if [ $rc -ne 0 ]; then tail -30 /root/autodl-tmp/logs/stage2_ext5_train.log >> "$LOG"; echo "FAILED_TRAIN" > "$STATUS"; exit 1; fi
ADAPTER=$(ls -d /dev/shm/stage2_ext5_out/stage2_qwen35_ext_fcot_5ep/v0-*/checkpoint-5000 2>/dev/null | tail -1)
[ -z "$ADAPTER" ] && ADAPTER=$(ls -d /dev/shm/stage2_ext5_out/stage2_qwen35_ext_fcot_5ep/v0-*/checkpoint-* 2>/dev/null | sort -V | tail -1)
echo "[$(date)] adapter=$ADAPTER" >> "$LOG"
if [ -z "$ADAPTER" ] || [ ! -f "$ADAPTER/adapter_model.safetensors" ]; then echo "FAILED_NO_ADAPTER" > "$STATUS"; exit 1; fi
echo "TRAIN_DONE $ADAPTER" > "$STATUS"

echo "[$(date)] merge start -> /dev/shm/stage2_ext5_merged" >> "$LOG"
cd /root/autodl-tmp/models
$PY -u /root/autodl-tmp/work/merge_stage2_ext5.py "$ADAPTER" /dev/shm/stage2_ext5_merged > /root/autodl-tmp/logs/merge_stage2_ext5.log 2>&1
rc=$?; echo "[$(date)] merge rc=$rc" >> "$LOG"
if [ $rc -ne 0 ]; then tail -20 /root/autodl-tmp/logs/merge_stage2_ext5.log >> "$LOG"; echo "FAILED_MERGE" > "$STATUS"; exit 1; fi

echo "[$(date)] vllm eval start" >> "$LOG"
cd $R5
ln -sf $R5/test_eval_rag_full480_ffpp.jsonl $R5/eval_full480_inputs/test_eval_rag_clip_lora_ffpp.jsonl
for t in cdf_v1 cdf_v2 dfdc wdf; do ln -sf $R5/test_eval_rag_full480_${t}.jsonl $R5/eval_full480_inputs/test_eval_rag_clip_lora_${t}.jsonl; done
$PY -u /root/autodl-tmp/work/vllm_eval_rag.py \
  --model /dev/shm/stage2_ext5_merged \
  --inputs eval_full480_inputs/test_eval_rag_clip_lora_ffpp.jsonl eval_full480_inputs/test_eval_rag_clip_lora_cdf_v1.jsonl eval_full480_inputs/test_eval_rag_clip_lora_cdf_v2.jsonl eval_full480_inputs/test_eval_rag_clip_lora_dfdc.jsonl eval_full480_inputs/test_eval_rag_clip_lora_wdf.jsonl \
  --out_dir eval_out --prefix s2ext5 --max_tokens 2048 --chunk 8 > /root/autodl-tmp/logs/stage2_ext5_vllm.log 2>&1
rc=$?; echo "[$(date)] vllm rc=$rc" >> "$LOG"
if [ $rc -ne 0 ]; then tail -30 /root/autodl-tmp/logs/stage2_ext5_vllm.log >> "$LOG"; echo "FAILED_VLLM" > "$STATUS"; exit 1; fi

echo "[$(date)] rescore start" >> "$LOG"
PAIRS=""
for t in ffpp cdf_v1 cdf_v2 dfdc wdf; do PAIRS="$PAIRS eval_full480_inputs/test_eval_rag_clip_lora_${t}.jsonl:eval_out/s2ext5_${t}.jsonl"; done
$PY -u scripts_run/rescore_rag_pfake.py --model_path /root/autodl-tmp/models/Qwen3.5-2B --adapter_path "$ADAPTER" --system_prompt scripts_run/prompts.txt --pairs $PAIRS > /root/autodl-tmp/logs/rescore_s2ext5.log 2>&1
rc=$?; echo "[$(date)] rescore rc=$rc" >> "$LOG"
if [ $rc -ne 0 ]; then tail -30 /root/autodl-tmp/logs/rescore_s2ext5.log >> "$LOG"; echo "FAILED_RESCORE" > "$STATUS"; exit 1; fi

echo "[$(date)] metrics start" >> "$LOG"
$PY -u /root/autodl-tmp/work/compute_stage2_ext5_metrics.py >> "$LOG" 2>&1
rc=$?; echo "[$(date)] metrics rc=$rc" >> "$LOG"
if [ $rc -ne 0 ]; then echo "FAILED_METRICS" > "$STATUS"; exit 1; fi
cp $R5/logs/stage2_ext5_eval_summary.txt /root/autodl-tmp/logs/stage2_ext5_final_summary.txt
echo "$ADAPTER" > /root/autodl-tmp/logs/stage2_ext5_adapter.txt
echo "DONE" > "$STATUS"
echo "[$(date)] stage2 ext5 all done" >> "$LOG"
