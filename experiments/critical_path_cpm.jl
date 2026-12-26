# julia --startup-file=no experiments/critical_path_cpm.jl
# CPM (critical path method) の最長経路・スラック exact core。
# DAG の各タスクに工期があり、Start->...->End の経路のうち最長が最短プロジェクト工期
# (= クリティカルパス)。その経路上のタスクはスラック 0 で、短い並列枝には余裕がある。
# Amdahl/Roofline (amdahl_speedup.jl, roofline_performance.jl) が並列/帯域の性能天井なら、
# CPM は依存関係 DAG の直列ボトルネック。gpu_pipeline/history_time_budget/pilot step の
# 処理・サンプリング段階の依存と待ち時間に対応する OR/スケジューリング古典。
using Test, Printf

path_duration(path, dur) = sum(dur[node] for node in path)

function critical_path(paths, dur)
    best_dur, best_path = -1, ()
    for p in paths
        d = path_duration(p, dur)
        if d > best_dur
            best_dur, best_path = d, p
        end
    end
    return best_dur, best_path
end

@testset "CPM: longest dependency chain sets minimum project duration" begin
    # 2 並列枝が C で合流する toy DAG。Start/End 工期 0。
    #   Start - A(2) - C(1) - End
    #   Start - B(3) - C(1) - End
    dur = Dict(:Start=>0, :A=>2, :B=>3, :C=>1, :End=>0)
    paths = [
        (:Start, :A, :C, :End),
        (:Start, :B, :C, :End),
    ]

    dA = path_duration(paths[1], dur)
    dB = path_duration(paths[2], dur)
    @test dA == 3
    @test dB == 4

    crit_dur, crit_path = critical_path(paths, dur)
    @test crit_dur == 4
    @test crit_path == (:Start, :B, :C, :End)

    # クリティカル経路 B,C はスラック 0。A 枝は 4-3=1 の余裕 (1 日遅れても全体は遅れない)。
    project_duration = crit_dur
    slack_A = project_duration - dA
    slack_B = project_duration - dB
    @test slack_A == 1
    @test slack_B == 0

    # 合流タスク C は両経路に含まれ、全体工期は max(枝)+C で決まる (直列ボトルネック)。
    @test maximum((2, 3)) + dur[:C] == project_duration

    # 並列化しても最長枝 (B) と共有 C は短縮されない = Amdahl 的な直列/依存の限界と対応。
    @printf("CPM: A-C path=%s, B-C path=%s; critical B-C duration=%s; slack A=%s, B/C=0; merge C shared\n",
            string(dA), string(dB), string(crit_dur), string(slack_A))
end
