# CUDA カーネル

MLMC のレベルを GPU 上で並列化するカーネルを置く。

- ツールチェーン: nvcc (CUDA 13.2) + MSVC (Visual Studio 2022)
- `mlmc_demo.cu`: ブラウン運動のパス汎関数 I = E[exp(∫W dt)] を MLMC で推定する。
  Brownian bridge カップリングで隣接レベルの差分 Δ_l = P_l - P_{l-1} を計算し、
  パイロット実行 → 最適サンプル割当 M_l ∝ √(V_l / C_l) → 本番推定までを行う。
- `box_tracer.cu`: 箱型シーンのパストレーサ (`src/path_tracer.jl` の CUDA 版)。
  バウンス深度をレベルとした MLMC を GPU で実行する。
- `moment_tracker.cu`: MomentTracker (窓付き走行モーメント) の CUDA 版。
  1 スレッド = 1 画素の窓で (vK, vH, c, b) を計算し、ホスト参照と相互検証する。
- ビルドと実行 (MSVC の環境を読み込んだ状態で。出力は `build/` へ):

  ```powershell
  cmd /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" && nvcc -arch=native -O3 box_tracer.cu -o ..\..\build\box_tracer.exe && ..\..\build\box_tracer.exe'
  ```
