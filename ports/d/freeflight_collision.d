// D port of experiments/freeflight_collision_mc_bridge.jl
// FE->CG bridge: volume free-flight collision estimator (Beer-Lambert + inverse-transform
// Exp + likelihood-ratio cancellation T/p = 1/sigma). Stdlib only, no external deps.
//
// Build/run (Windows, toolchains are on disk but off the non-interactive PATH):
//   LDC : set LDC=C:\Users\lagma\AppData\Local\Programs\ldc2-1.43.0-windows-x64\bin
//         "%LDC%\ldc2.exe" -of=%TEMP%\ff_ldc.exe -od=%TEMP% ports\d\freeflight_collision.d
//         %TEMP%\ff_ldc.exe
//   DMD : cmd /c "C:\D\dmd2\dmd2vars64.bat && dmd -of=%TEMP%\ff_dmd.exe -od=%TEMP% ports\d\freeflight_collision.d && %TEMP%\ff_dmd.exe"
//
// NOTE: D RNG stream (Mt19937 seed 20261226) differs from Julia MersenneTwister, so per-path
// values do NOT match; verification is distributional convergence to the analytic/Julia MC
// reference (loose MC tolerances), not bitwise equality.
import std.stdio : writeln;
import std.random : Mt19937, uniform;
import std.math : log, exp, abs;

// One free-flight collision path. sigma=extinction, h=source strength, D=ray length.
// X=-log(U)/sigma ~ Exp(sigma); score = (X<D) ? h/sigma : 0  (LR T/p = e^{-sX}/(sigma e^{-sX})).
double collisionScore(ref Mt19937 rng, double sigma, double h, double D) {
    double u = uniform(0.0, 1.0, rng);
    double X = -log(u)/sigma;
    if (X < D) {
        return h/sigma;
    }
    return 0.0;
}

int main() {
    const double sigma = 2.0, h = 1.0, D = 1.0;
    const size_t N = 300_000;

    Mt19937 rng;
    rng.seed(20261226u);

    double s = 0.0, s2 = 0.0;
    foreach (i; 0..N) {
        double c = collisionScore(rng, sigma, h, D);
        s += c;
        s2 += c*c;
    }
    double mean = s/N;
    double varMC = (s2 - s*s/N)/(N-1);   // corrected sample variance, matches Julia /(N-1)

    double eD = exp(-sigma*D);
    double pHit = 1.0 - eD;
    double c0 = h/sigma;
    double Ld = c0*pHit;
    double varExact = c0*c0*pHit*(1.0-pHit);

    writeln("Free-flight collision D port (stdlib only):");
    writeln("  N=", N, " sigma=", sigma, " h=", h, " D=", D, " seed=Mt19937(20261226)");
    writeln("  MC   mean=", mean, "  var=", varMC);
    writeln("  exact mean=", Ld, "  var=", varExact, "  p_hit=1-e^-2=", pHit, " score {0,", c0, "}");
    writeln("  Julia MC reference: mean=0.43240 var=0.02923 SE=0.00031 (Julia seed 20261226)");

    bool ok = abs(mean-Ld) < 0.01
           && abs(varMC-varExact) < 0.005
           && abs(eD-0.1353352832366127) < 1e-9
           && abs(Ld-0.4323323583816936) < 1e-9;
    writeln(ok ? "PASS: D MC matches analytic/Julia reference within tolerance"
               : "FAIL: tolerance mismatch");
    return ok ? 0 : 1;
}
