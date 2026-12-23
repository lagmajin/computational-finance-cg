"""
ComputationalFinanceCG

計算金融の分散低減・多層サンプリング手法を 3DCG (パストレーシング) へ
輸入するための研究用コア。
"""
module ComputationalFinanceCG

using Random
using Statistics

export EXACT_I, f_toy, level_value, mlmc_estimate, mlmc_optimal_samples
export BoxScene, delta_sample, plain_sample, level_stats, mlmc_run
export delta_from_us, delta_sample_antithetic, delta_sample_rr
export path_values, delta_sample_rr_opt, delta_sample_gated
export path_trace, zbin, conditional_second_moments, delta_sample_rr_cond
export mom_variance, hill_moment, subsampling_ci, recommended_window
export MomentTracker, push_sample!, moments, beta_diff, beta_multiscale
export reuse_worth
export env_radiance, nee_env, mimc_delta, plain_nee_sample, mimc_run, mimc_adaptive
export mimc_delta_window, mimc_run_windowed, mimc_path_values, nee_env_hole
export nee_env_glass
export coupled_path_values, mimc_grow, mimc_fixed_set
export GlassScene, sphere_hit, refract, caustic_sample
export CausticProposal, caustic_proposal, caustic_pdf, MixedAim
export trace_segment, glass_delta, glass_path_values, mlmc_run_coupled
export glass_path_values!
export glass_delta_window, glass_path_values_window, glass_delta_cmc
export glass_rr_second_moments, glass_delta_rr, glass_delta_window_hybrid
export glass_mimc_path_values

# --- 1D トイ問題 ---------------------------------------------------------
# I = ∫₀¹ f(x) dx を、レベル l で [0,1] を 2^l 区間に分割した中点近似で推定する。
# 同じ一様乱数 u を隣接レベルで共有することで P_l と P_{l-1} を強く相関させる
# (Brownian bridge カップリングの最も単純な形)。

f_toy(x::Real) = 1 + x^2

# 中点近似の極限値: ∫₀¹ (1 + x²) dx = 4/3
const EXACT_I = 4 / 3

"""
    level_value(u, l)

レベル `l` の推定値 P_l(u)。`u ∈ [0, 1)` を 1 サンプルとして使う。
"""
function level_value(u::Float64, l::Int)
    n = 1 << l
    i = min(floor(Int, u * n), n - 1)
    x = (i + 0.5) / n
    return f_toy(x)
end

"""
    mlmc_estimate(; L=6, samples=4000, rng=Xoshiro(42))

E[P_L] = E[P_0] + Σ_{l=1}^L E[P_l - P_{l-1}] を各レベル `samples` 個で推定し、
(推定値, レベルごとの差分の標本分散) を返す。
"""
function mlmc_estimate(; L::Int = 6, samples::Int = 4000, rng::AbstractRNG = Xoshiro(42))
    estimate = 0.0
    variances = zeros(L + 1)
    for l in 0:L
        vals = Vector{Float64}(undef, samples)
        for k in 1:samples
            u = rand(rng)
            vals[k] = level_value(u, l) - (l == 0 ? 0.0 : level_value(u, l - 1))
        end
        estimate += sum(vals) / samples
        variances[l + 1] = samples > 1 ? var(vals) : 0.0
    end
    return estimate, variances
end

"""
    mlmc_optimal_samples(variances, costs; ϵ)

MLMC の最適サンプル数 M_l = 2 ε^{-2} √(V_l / C_l) Σ_k √(V_k C_k)。
"""
function mlmc_optimal_samples(variances::AbstractVector, costs::AbstractVector; ϵ::Float64)
    s = sum(sqrt.(variances .* costs))
    return ceil.(Int, (2 / ϵ^2) .* sqrt.(variances ./ costs) .* s)
end

include("path_tracer.jl")
include("mimc.jl")
include("glass.jl")

end
