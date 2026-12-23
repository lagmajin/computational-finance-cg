# computational-finance-cg

計算金融 (computational finance) で発展した分散低減・多層サンプリングの考え方を
3DCG のレンダリング (パストレーシング) へ輸入する研究リポジトリ。

## 研究概要

金融工学では、将来の株価などを大量にシミュレーションして金融商品の価値を計算する。
これはパストレーシングと同様、高次元の確率積分

$$
I = \mathbb{E}[f(X)] = \int f(x)\, dx
$$

を扱う問題である。

輸入したい技術:

| 手法 | CG への応用 |
| --- | --- |
| Multilevel Monte Carlo (MLMC) | 粗いレンダリングと精密レンダリングの差分計算 |
| Multi-Index Monte Carlo | 空間・時間・反射深度の同時最適化 |
| Antithetic Variates | 対になる光路でノイズを相殺 |
| Conditional Monte Carlo | 一部のランダム計算を解析的に消去 |
| Brownian Bridge | サンプリングの実効次元削減 |
| Rare Event Simulation | コースティクスなど低確率・高寄与の光路 |
| Optimal Stopping | 計算を打ち切るタイミングの最適化 |

## MLMC (Multilevel Monte Carlo)

$$
E[P_L] = E[P_0] + \sum_{l=1}^{L} E[P_l - P_{l-1}]
$$

4K 画像を描画する場合を考える:

- 低精度の近似モデルを大量に計算
- 中精度モデルとの差分を少量計算
- 高精度モデルとの残りの差分だけをさらに計算

隣接する精度の計算をうまく相関させれば、差分の分散を小さくできる。
レベル l の 1 サンプルあたりコストを C_l、差分の分散を V_l とすると、
最適なサンプル数は M_l ∝ √(V_l / C_l) で与えられる。

## リポジトリ構成

| パス | 役割 |
| --- | --- |
| `src/` | Julia 実装 (MLMC コア + トイパストレーサ + MIMC + ガラス球/レアイベント) |
| `experiments/` | 実験スクリプト |
| `kernels/cuda/` | CUDA カーネル |
| `kernels/hlsl/` | HLSL シェーダ |
| `docs/` | 研究ノート (`research-notes.md`) と成果のまとめ (`findings.md`) |
| `test/` | Julia テスト |
| `data/` | 入力データ (追跡対象外) |

## 開発環境

- Julia: 1.13.5 (juliaup 経由。`%LOCALAPPDATA%\Microsoft\WindowsApps\julia.exe`)
- CUDA: nvcc 13.2 + MSVC (Visual Studio 2022), GPU: RTX 4070 Ti
- HLSL: dxc 1.9

## ロードマップ

- [x] リポジトリ立ち上げ
- [x] MLMC コアの実装と検証 (Julia 1D トイ + CUDA Brownian bridge デモ)
- [x] パストレーサのトイ実装へ MLMC を適用 (箱型シーン、レベル = バウンス数)
- [x] Multi-Index MC (バウンス深度 × 環境光 NEE の角度層別)
- [x] ガラス球 + 開口のレアイベント推定 (重点サンプリングで効率比 37×)
- [x] レンズ経由の開口を狙う IS (混合提案で効率比 61.6×)
- [x] MLMC × レアイベント IS (パイロット分散推定の不安定さを確認)
- [x] 結合パイロット分散推定で名目 RMSE をキャリブレーション
- [x] MLMC×IS の掃引 (低 albedo で IS が得、高 albedo で損という境界を特定)
- [x] 重み窓付き推定器 (albedo 0.9 で MLMC コスト代理比 0.40)
- [x] 重み窓の MLMC パイプライン統合 (エンドツーエンドのコスト比 0.20)
- [x] 開口狙い NEE (ライトサンプリング): 角度軸の分散が実質ゼロ、境界 (40,0)
- [x] 最小境界の区間確定 (箱型・ガラス球とも (40,7)、開口 NEE なら (40,0))
- [x] CUDA/HLSL カーネルの CPU 相互検証 (モーメント・β・割当・パイプライン)
- [x] 履歴混合の最適重み β* の理論・実測一致 (定常で 1/ḡ²)
- [x] 一般 β* 式 (共分散・バイアス込み) の全列挙検証
- [x] 対偶法の ρ モデル (効率 = 1/(1+ρ)、希釈則、ゲート構造)
- [x] ペア履歴の一括/成分別/破棄の容量-精度比較
- [x] Brownian bridge によるサンプリングの実効次元削減
  (95% 分散に必要な次元: 標準 16 超 → ブラウン橋 2-3)
- [ ] Rare event simulation をコースティクスへ応用
- [ ] 窓付き β 推定の実レンダラでの安定化 (未解決)
- [ ] 空間履歴と時間履歴の最適な統合 (空間は現状吸収される)
