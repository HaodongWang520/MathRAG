$ErrorActionPreference = 'Continue'
$root = 'E:\hd_st\datamining\final'
Set-Location $root
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'
$env:HF_ENDPOINT = 'https://hf-mirror.com'
$env:OMP_NUM_THREADS = '8'
$py = 'E:\Anaconda\python.exe'
$ft = 'diagnosis_out\models\bge_ft_mse'
$base = 'BAAI/bge-reranker-base'

$runs = @(
  @{ name = 'base24_ft'; dev = 'dev_d4000_p1500_n0_rrf_bm25_sparse_f24'; test = 'test_d4000_p1500_n0_rrf_bm25_sparse_f24'; out = 'bge2000_base24_ft'; model = $ft },
  @{ name = 'nw_zs';      dev = 'nw_dev_f26_minilm_g'; test = 'nw_test_f26_minilm_g'; out = 'bge2000_nw_zs'; model = $base },
  @{ name = 'nw_ft';      dev = 'nw_dev_f26_minilm_g'; test = 'nw_test_f26_minilm_g'; out = 'bge2000_nw_ft'; model = $ft },
  @{ name = 'old_ft';     dev = 'dev_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm_g'; test = 'test_d4000_p1500_n0_rrf_bm25_sparse_f26_minilm_g'; out = 'bge2000_old_ft'; model = $ft }
)

foreach ($r in $runs) {
  & $py scripts\53_bge_arm_gpu.py --dev-cache $r.dev --test-cache $r.test --model $r.model --out $r.out *> "diagnosis_out\run_$($r.name).log"
  "=== $($r.name) exit=$LASTEXITCODE ===" | Add-Content diagnosis_out\run_all.log
  Get-Content "diagnosis_out\run_$($r.name).log" | Where-Object { $_ -match 'GBDT 全池|BGE K|上限' } | Add-Content diagnosis_out\run_all.log
}
"ALL DONE" | Add-Content diagnosis_out\run_all.log
