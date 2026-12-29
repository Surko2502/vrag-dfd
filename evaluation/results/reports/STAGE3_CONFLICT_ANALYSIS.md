Stage3 RFT vs Stage2 full 冲突样本分析（检索 top-5 多数票错误时）
格式：测试集 s2full_vllm: ret_ok / acc_ok / conf / acc_conf / follow_wrong | s3rft_vllm: 同
ffpp s2full_vllm: ret_ok=411 acc_ok=0.983 conf=69 acc_conf=0.348 follow_wrong=0.652 | s3rft_vllm: ret_ok=411 acc_ok=0.968 conf=69 acc_conf=0.246 follow_wrong=0.754
cdf_v1 s2full_vllm: ret_ok=88 acc_ok=0.864 conf=32 acc_conf=0.094 follow_wrong=0.906 | s3rft_vllm: ret_ok=88 acc_ok=0.864 conf=32 acc_conf=0.094 follow_wrong=0.906
cdf_v2 s2full_vllm: ret_ok=77 acc_ok=0.727 conf=43 acc_conf=0.372 follow_wrong=0.628 | s3rft_vllm: ret_ok=77 acc_ok=0.766 conf=43 acc_conf=0.372 follow_wrong=0.628
dfdc s2full_vllm: ret_ok=79 acc_ok=0.823 conf=41 acc_conf=0.268 follow_wrong=0.732 | s3rft_vllm: ret_ok=79 acc_ok=0.861 conf=41 acc_conf=0.220 follow_wrong=0.780
wdf s2full_vllm: ret_ok=81 acc_ok=0.852 conf=39 acc_conf=0.410 follow_wrong=0.590 | s3rft_vllm: ret_ok=81 acc_ok=0.864 conf=39 acc_conf=0.436 follow_wrong=0.564
