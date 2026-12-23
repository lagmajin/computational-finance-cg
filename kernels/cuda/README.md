# CUDA カーネル

MLMC のレベルを GPU 上で並列化するカーネルを置く。

- ツールチェーン: nvcc (CUDA 13.2)
- ビルド例: `nvcc -arch=sm_80 -O3 mc_mlmc.cu -o build/mc_mlmc`
- 出力は `build/` (git 管理外) へ。
