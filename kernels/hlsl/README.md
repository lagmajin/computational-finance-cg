# HLSL シェーダ

MLMC の差分サンプリングを GPU 上で試すための HLSL を置く。

- `mlmc_toy.hlsl`: 1D トイ問題の差分 Δ_l をスレッドごとに計算するコンピュートシェーダ。
- `mlmc_beta.hlsl`: K/H の窓から (vK, vH, c, b) と β を計算するコンピュートシェーダ
  (CUDA 版 `moment_tracker.cu` と同じ定義)。
- ツールチェーン: dxc 1.9
- コンパイル例:
  - `dxc -T cs_6_0 -E CSMain mlmc_toy.hlsl -Fo build/mlmc_toy.cso`
  - `dxc -T cs_6_0 -E CSMain mlmc_beta.hlsl -Fo build/mlmc_beta.cso`
- 出力は `build/` (git 管理外) へ。
