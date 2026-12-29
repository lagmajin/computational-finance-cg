// D port of experiments/cosine_hemisphere_is_bridge.jl
// FE->CG bridge (direct lighting / BSDF importance sampling): diffuse hemisphere integral
// I = int_H L cos(theta) d omega = pi for uniform radiance L=1. (phi, mu=cos theta),
// d omega = dphi dmu, mu in [0,1].
//   uniform hemisphere area pdf p_u = 1/(2pi): estimator f/p = 2pi mu; mu~U[0,1],
//     E[2pi mu]=pi, Var = pi^2/3.
//   cosine-weighted / Lambert BSDF pdf p_c = mu/pi: likelihood ratio f/p_c = mu/(mu/pi)=pi,
//     a CONSTANT (zero-variance / perfect IS for the diffuse cosine integrand); inverse-CDF
//     cosine sample mu_cos = sqrt(U) (density 2mu).
// Stdlib only. D RNG stream (Mt19937 seed 20261232) differs from Julia MersenneTwister; verify
// distributional MC convergence to analytic moments, not bitwise equality.
//
// Build/run (artifacts to TEMP; toolchains on disk off the non-interactive PATH):
//   LDC : C:\Users\lagma\AppData\Local\Programs\ldc2-1.43.0-windows-x64\bin\ldc2.exe
//         -of=%TEMP%\hemi_ldc.exe -od=%TEMP% ports\d\hemisphere_bsdf_sampling.d && %TEMP%\hemi_ldc.exe
//   DMD : cmd /c "C:\D\dmd2\dmd2vars64.bat && dmd -of=%TEMP%\hemi_dmd.exe -od=%TEMP% ports\d\hemisphere_bsdf_sampling.d && %TEMP%\hemi_dmd.exe"
import std.stdio : writeln;
import std.random : Mt19937, uniform;
import std.math : sqrt, abs;

enum PI_D = 3.141592653589793;

// Uniform solid-angle hemisphere estimator for diffuse L=1: 2*pi*mu, mu=cos theta ~ U[0,1].
double uniformHemiEstimator(ref Mt19937 rng) {
    double mu = uniform(0.0, 1.0, rng);
    return 2.0*PI_D*mu;
}

int main() {
    const size_t N = 300_000;

    // Analytic moments (Float port of the Julia exact/seeded reference).
    double meanExact = PI_D;                 // E[2 pi mu] = 2 pi * 1/2 = pi
    double varExact  = PI_D*PI_D/3.0;        // 4 pi^2 E[mu^2] - pi^2, E[mu^2]=1/3 -> pi^2/3

    // Cosine-weighted perfect IS, deterministic inverse-CDF + LR cancellation (no RNG needed).
    double u = 0.5;                          // any U in (0,1)
    double muCos = sqrt(u);                  // cosine-weighted inverse CDF (density 2mu)
    double pCos = muCos/PI_D;                // Lambert cosine pdf w.r.t. solid angle = mu/pi
    double cosineScore = muCos/pCos;         // integrand L*mu=mu divided by p_c -> pi constant

    Mt19937 rng;
    rng.seed(20261232u);

    double s = 0.0, s2 = 0.0;
    foreach (i; 0..N) {
        double e = uniformHemiEstimator(rng);
        s += e;
        s2 += e*e;
    }
    double mean = s/N;
    double varMC = (s2 - s*s/N)/(N-1);       // corrected sample variance, matches Julia /(N-1)

    writeln("Hemisphere/BSDF IS D port (stdlib only):");
    writeln("  N=", N, " L=1 seed=Mt19937(20261232)");
    writeln("  uniform MC mean=", mean, "  var=", varMC);
    writeln("  exact mean=pi=", meanExact, "  var=pi^2/3=", varExact);
    writeln("  cosine-weighted perfect-IS score=", cosineScore,
            " (constant pi, zero var); mu_cos=sqrt(U), p_c=mu/pi");
    writeln("  Julia MC reference: mean=3.13792 var=3.2895 (exact pi=3.14159, pi^2/3=3.28987), seed 20261228");

    bool ok = abs(mean-meanExact) < 0.02
           && abs(varMC-varExact) < 0.05
           && abs(cosineScore-PI_D) < 1e-9
           && abs(muCos-sqrt(0.5)) < 1e-12;
    writeln(ok ? "PASS: D hemisphere/BSDF MC matches analytic/Julia reference within tolerance"
               : "FAIL: tolerance mismatch");
    return ok ? 0 : 1;
}
