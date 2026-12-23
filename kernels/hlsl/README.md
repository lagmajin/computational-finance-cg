# HLSL シェーダ

MLMC の差分サンプリングを GPU 上で試すための HLSL を置く。

- ツールチェーン: dxc 1.9
- コンパイル例: `dxc -T cs_6_0 -E CSMain mlmc.hlsl -Fo build/mlmc.cso`
- 出力は `build/` (git 管理外) へ。
