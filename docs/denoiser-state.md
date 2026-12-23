# デノイザ状態交換の仕様 (SVGF / NRD RELAX / REBLUR 比較用)

同一入力から本リポジトリの推定器と SVGF/NRD を比較するための最小仕様。
Issue #5 のチェックリスト「SVGF・NRD 比較に向けた定義の共有」に対応する。
指標の測定例は `docs/research-notes.md` にある。

## 入力 (フレーム t、画素 p)

- `K_t(p)`: 現在フレームの推定値 (パストレーシングの結果)
- `Y_t(p)`: 再投影・光量補正済みの履歴 (= g·H)
- `A(p)`: アルベド、`N(p)`: 法線、`Z(p)`: 深度、`MV(p)`: モーションベクトル
- `h(p)`: 履歴長 (有効試行数)

## 状態量

| 手法 | 保存する状態 |
| --- | --- |
| 固定 β | β のみ |
| 適応 (本リポジトリ) | 直近 T の (K, Y)、またはバッチ平均 K 個 |
| SVGF | 色履歴、履歴長 h、m1/m2 モーメント、法線・深度履歴 |
| NRD RELAX | 色履歴、履歴長、前フレームの分散、法線・深度履歴 |
| NRD REBLUR | 色履歴、履歴長、分散、法線・深度履歴 (フィルタ半径を持つ) |

## β* との接続

- SVGF の分散推定 `m2 - m1²` → β* の `V_K` に対応 (指数的忘却は有効試行数 ≈ 1/a)
- 履歴長 h → 有効試行数 (MoM のバッチ数に対応)
- 履歴 Y の分散 `V_Y = g²V_H + H²V(g)`
- `β* = clamp((V_K - C)/(V_K + V_Y - 2C + b²), 0, 1)` で各手法の重みを統一的に評価できる

## 指標 (定義は研究ノート)

- 定常MSE: 収束後の `mean((e_t - μ_t)²)`
- 残像: ステップ直後 20 フレームの最大二乗誤差
- 時間差誤差: `mean((Δe_t - Δμ_t)²)`

## 疑似コード

```
for t in frames:
    K_t = render()
    (Y_t, h_t) = reproject(history, MV)
    Y_t *= g_t
    (m1, m2) = update_moments(m1, m2, K_t)
    VK = m2 - m1^2
    (VY, C, b) = moments(history)
    beta = clamp((VK - C) / (VK + VY - 2C + b^2), 0, 1)   # 分母 ≈ 0 なら 0.5
    e_t = (1 - beta) * K_t + beta * Y_t
    history = e_t
```

## 検算 (experiments/history_covariance.jl に実装済み)

- 等重み窓: `m2 - m1² = (n-1)/n · Var`
- 指数忘却: `m2 - m1²` は `E[x²] - E[x]²` の平滑化推定 (有効試行数 1/a)
