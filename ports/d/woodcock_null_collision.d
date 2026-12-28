// D port of experiments/woodcock_null_collision_bridge.jl
// FE->CG bridge: Woodcock/delta tracking (null/virtual collisions) for volume free-flight.
// Majorant extinction sigma_bar >= sigma(x); candidate distance Exp(sigma_bar), real
// collision accepted with sigma(x)/sigma_bar, otherwise a null collision and continue.
// Poisson thinning -> real events rate sigma, null rate sigma_bar-sigma; geometric stopping.
// Stdlib only. Homogeneous inflated-majorant toy (sigma=1, sigma_bar=2); heterogeneous
// piecewise/adaptive majorant is the production volume-rendering extension.
//
// Build/run (Windows, toolchains on disk off the non-interactive PATH; artifacts to TEMP):
//   LDC : set LDC=C:\Users\lagma\AppData\Local\Programs\ldc2-1.43.0-windows-x64\bin
//         "%LDC%\ldc2.exe" -of=%TEMP%\wc_ldc.exe -od=%TEMP% ports\d\woodcock_null_collision.d
//         %TEMP%\wc_ldc.exe
//   DMD : cmd /c "C:\D\dmd2\dmd2vars64.bat && dmd -of=%TEMP%\wc_dmd.exe -od=%TEMP% ports\d\woodcock_null_collision.d && %TEMP%\wc_dmd.exe"
//
// D RNG stream (Mt19937 seed 20261227) differs from Julia MersenneTwister; verify distributional
// convergence to analytic/Julia MC reference with loose MC tolerances, not bitwise equality.
import std.stdio : writeln;
import std.random : Mt19937, uniform;
import std.math : log, exp, abs;

struct WoodcockHit {
    double dist;   // total distance to first real collision
    long nulls;    // number of null/virtual collisions before it
}

// Sequential Woodcock/delta tracking free flight in a homogeneous toy medium.
WoodcockHit woodcockSample(ref Mt19937 rng, double sigmaBar, double sigma) {
    double x = 0.0;
    long nulls = 0;
    while (true) {
        x += -log(uniform(0.0, 1.0, rng))/sigmaBar;   // majorant candidate free-flight step
        if (uniform(0.0, 1.0, rng) < sigma/sigmaBar) { // real collision accept prob
            WoodcockHit h;
            h.dist = x;
            h.nulls = nulls;
            return h;
        }
        nulls += 1;                                   // null collision: same medium, continue
    }
    assert(0); // unreachable: while(true) always returns on a real accept
}

int main() {
    const double sigmaBar = 2.0, sigma = 1.0, D = 1.0;
    const size_t N = 300_000;

    // Exact thinning / geometric moments (Rational in Julia; Float here for the MC port).
    const double pAccept = sigma/sigmaBar;           // 1/2
    const double realRate = sigmaBar*pAccept;        // = sigma = 1
    const double nullRate = sigmaBar*(1.0-pAccept);  // = sigmaBar-sigma = 1
    const double eD = exp(-sigma*D);                 // e^{-1} transmittance
    const double meanDistExact = 1.0/sigma;          // Exp(sigma) real free-flight mean
    const double meanNullExact = (sigmaBar-sigma)/sigma; // geometric (1-p)/p = 1

    Mt19937 rng;
    rng.seed(20261227u);

    double sumDist = 0.0, sumNull = 0.0;
    long beyondD = 0;
    foreach (i; 0..N) {
        WoodcockHit h = woodcockSample(rng, sigmaBar, sigma);
        sumDist += h.dist;
        sumNull += h.nulls;
        if (h.dist > D) beyondD += 1;
    }
    double meanDist = sumDist/N;
    double meanNull = sumNull/N;
    double trans = cast(double)beyondD/N;

    writeln("Woodcock null-collision D port (stdlib only):");
    writeln("  N=", N, " sigma_bar=", sigmaBar, " sigma=", sigma, " D=", D, " seed=Mt19937(20261227)");
    writeln("  thinning: p_accept=", pAccept, " real_rate=", realRate, " null_rate=", nullRate,
            "  E[K]=1/p=", 1.0/pAccept, " E[null]=", meanNullExact);
    writeln("  MC mean dist=", meanDist, " (exact ", meanDistExact, "), mean nulls=", meanNull,
            " (exact ", meanNullExact, "), P(X>D)=", trans, " (exact e^-1=", eD, ")");
    writeln("  Julia MC reference: mean dist=1.0019 nulls=1.0037 trans=0.36876 (exact 0.36788), seed 20261227");

    bool ok = abs(meanDist-meanDistExact) < 0.02
           && abs(meanNull-meanNullExact) < 0.02
           && abs(trans-eD) < 0.01
           && abs(pAccept-0.5) < 1e-12
           && abs(realRate-sigma) < 1e-12
           && abs(nullRate-(sigmaBar-sigma)) < 1e-12
           && abs(eD-0.36787944117144233) < 1e-12;
    writeln(ok ? "PASS: D Woodcock MC matches thinning/analytic/Julia reference within tolerance"
               : "FAIL: tolerance mismatch");
    return ok ? 0 : 1;
}
