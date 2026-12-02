$ErrorActionPreference = 'Continue'
$root = 'E:\hd_st\datamining\final'
Set-Location $root
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'
$env:HF_ENDPOINT = 'https://hf-mirror.com'
$env:OMP_NUM_THREADS = '6'
$py = 'E:\Anaconda\python.exe'
$base = 'BAAI/bge-reranker-base'

# 补三条 @2000 零样本臂，补齐「架构组件递进」图
$runs = @(
  @{ name = 'groute24';  dev = 'dev_d4000_p1500_n0_rrf_bm25_sparse_f24_graphroute'; test = 'test_d4000_p1500_n0_rrf_bm25_sparse_f24_graphroute'; out = 'bge2000_groute24' },
  @{ name = 'minilm24';  dev = 'dev_d4000_p1500_n0_rrf_bm25_sparse_f24_minilm';     test = 'test_d4000_p1500_n0_rrf_bm25_sparse_f24_minilm';     out = 'bge2000_minilm24' },
  @{ name = 'minilm26';  dev = 'dev_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm';     test = 'test_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm';     out = 'bge2000_minilm26' }
)
foreach ($r in $runs) {
  & $py scripts\53_bge_arm_gpu.py --dev-cache $r.dev --test-cache $r.test --model $base --out $r.out *> "diagnosis_out\run_$($r.name).log"
  "=== $($r.name) exit=$LASTEXITCODE ===" | Add-Content diagnosis_out\run_chart_inputs.log
}
"ARMS DONE" | Add-Content diagnosis_out\run_chart_inputs.log

# 新权重下的 29 维特征消融
& $py scripts\56_feature_ablation_nw.py *> diagnosis_out\s56_ablation_nw.log
"=== ablation exit=$LASTEXITCODE ===" | Add-Content diagnosis_out\run_chart_inputs.log
"ALL DONE" | Add-Content diagnosis_out\run_chart_inputs.log
