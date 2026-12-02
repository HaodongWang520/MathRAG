$ErrorActionPreference = 'Continue'
$root = 'E:\hd_st\datamining\final'
Set-Location $root
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'
$env:HF_ENDPOINT = 'https://hf-mirror.com'
$env:OMP_NUM_THREADS = '6'
$py = 'E:\Anaconda\python.exe'
$ft = 'diagnosis_out\models\bge_ft_mse'
$base = 'BAAI/bge-reranker-base'

# 1) 补算两条臂的「微调 CE + 融合」，让图 2 三组都有一致的第三根柱
& $py scripts\54_blend_arm.py --arm bge2000_old_ft --dev-cache dev_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm_g --test-cache test_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm_g --tag old_ft *> diagnosis_out\s54_old_ft.log
"=== blend old_ft exit=$LASTEXITCODE ===" | Add-Content diagnosis_out\run_k40.log
& $py scripts\54_blend_arm.py --arm bge2000_base24_ft --dev-cache dev_d4000_p1500_n0_rrf_bm25_sparse_f24 --test-cache test_d4000_p1500_n0_rrf_bm25_sparse_f24 --tag base24_ft *> diagnosis_out\s54_base24_ft.log
"=== blend base24_ft exit=$LASTEXITCODE ===" | Add-Content diagnosis_out\run_k40.log

# 2) K40 扩展（六条臂）
$arms = @(
  @{ tag='nw_ft';      arm='bge2000_nw_ft';     dev='nw_dev_f26_minilm_g'; test='nw_test_f26_minilm_g'; model=$ft },
  @{ tag='nw_zs';      arm='bge2000_nw_zs';     dev='nw_dev_f26_minilm_g'; test='nw_test_f26_minilm_g'; model=$base },
  @{ tag='old_ft';     arm='bge2000_old_ft';    dev='dev_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm_g'; test='test_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm_g'; model=$ft },
  @{ tag='base_ft';    arm='bge2000_base24_ft'; dev='dev_d4000_p1500_n0_rrf_bm25_sparse_f24'; test='test_d4000_p1500_n0_rrf_bm25_sparse_f24'; model=$ft },
  @{ tag='base_zs';    arm='bge2000_base24';    dev='dev_d4000_p1500_n0_rrf_bm25_sparse_f24'; test='test_d4000_p1500_n0_rrf_bm25_sparse_f24'; model=$base },
  @{ tag='old_zs';     arm='bge2000';           dev='dev_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm_g'; test='test_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm_g'; model=$base }
)
foreach ($a in $arms) {
  & $py scripts\58_k40_extend.py --arm $a.arm --dev-cache $a.dev --test-cache $a.test --model $a.model --tag $a.tag *> "diagnosis_out\k40_$($a.tag).log"
  "=== k40 $($a.tag) exit=$LASTEXITCODE ===" | Add-Content diagnosis_out\run_k40.log
}
"ALL DONE" | Add-Content diagnosis_out\run_k40.log
