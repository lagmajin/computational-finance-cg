// D port of the Russian-roulette path-score MC hot loop
// (Julia: experiments/rr_path_variance_ess_bridge.jl, rr_antithetic_pair_bridge.jl,
//  light_path_rr_bridge.jl, rr_control_variate_bridge.jl).
//
// Single-scatter N=2, current vertex measurement h=1, albedo rho=1/2, deterministic future
// contribution mu = h*rho = 1/2. Play RR with survival q:
//   terminate (prob 1-q): score = h                      (no future)
//   survive   (prob q)  : score = h + (rho/q)*? -- the future mu is RR-weighted by 1/q,
//                        so continued score = h + mu/q  (throughput compensation).
// Exact moments (q-independent mean):
//   E[C] = h + mu = 3/2
//   Var(C) = mu^2 (1-q)/q ;  q=1/2 -> 1/4, q=3/4 -> 1/12.
// Stdlib only. D RNG stream (Mt19937) differs from Julia MersenneTwister even at the same
// seed; verify distributional MC convergence to the analytic/Julia reference, not bitwise.
//
// Build/run (artifacts to TEMP; toolchains off the non-interactive PATH but on disk):
//   LDC : C:\Users\lagma\AppData\Local\Programs\ldc2-1.43.0-windows-x64\bin\ldc2.exe
//         -of=%TEMP%\rr_ldc.exe -od=%TEMP% ports\d\rr_path_score.d  &&  %TEMP%\rr_ldc.exe
//   DMD : cmd /c "C:\D\dmd2\dmd2vars64.bat && dmd -of=%TEMP%\rr_dmd.exe -od=%TEMP% ports\d\rr_path_score.d && %TEMP%\rr_dmd.exe"
import std.stdio : writeln;
import std.random : Mt19937, uniform;
import std.math : abs;

// One RR-terminated path score for the deterministic-future N=2 toy.
double rrScore(ref Mt19937 rng, double q, double h, double mu) {
    double u = uniform(0.0, 1.0, rng);
    if (u > q) {
        return h;            // RR terminate (prob 1-q): current measurement only
    }
    return h + mu/q;         // survive (prob q): future mu with 1/q throughput compensation
}

int main() {
    const double h = 1.0;
    const double rho = 0.5;
    const double mu = h*rho; // 0.5 deterministic future contribution
    const double q = 0.5;
    const size_t N = 300_000;

    Mt19937 rng;
    rng.seed(20261230u);

    double s = 0.0, s2 = 0.0;
    foreach (i; 0..N) {
        double c = rrScore(rng, q, h, mu);
        s += c;
        s2 += c*c;
    }
    double mean = s/N;
    double varMC = (s2 - s*s/N)/(N-1);   // corrected sample variance, matches Julia /(N-1)

    // Analytic reference (Float port of the Rational Julia moments).
    double meanExact = h + mu;                 // 3/2, q-independent
    double varQhalf = mu*mu*(1.0-q)/q;         // q=1/2 -> 1/4
    double varQ34   = mu*mu*(1.0-0.75)/0.75;   // q=3/4 -> 1/12

    writeln("RR path-score D port (stdlib only):");
    writeln("  N=", N, " h=", h, " rho=", rho, " mu=", mu, " q=", q, " seed=Mt19937(20261230)");
    writeln("  MC   mean=", mean, "  var=", varMC);
    writeln("  exact mean=", meanExact, " (q-independent h+mu), var(q=1/2)=", varQhalf,
            ", var(q=3/4)=", varQ34);
    writeln("  Julia MC reference: mean~1.5, var~0.25 (deterministic F=1/2; random-F CV study var 0.375/0.125)");

    bool ok = abs(mean-meanExact) < 0.01
           && abs(varMC-varQhalf) < 0.005
           && abs(meanExact-1.5) < 1e-12
           && abs(varQhalf-0.25) < 1e-12
           && abs(varQ34-1.0/12.0) < 1e-9;
    writeln(ok ? "PASS: D RR path MC matches analytic/Julia reference within tolerance"
               : "FAIL: tolerance mismatch");
    return ok ? 0 : 1;
}
