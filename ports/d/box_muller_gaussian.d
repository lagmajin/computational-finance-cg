// D port of experiments/box_muller_gaussian_bridge.jl
// FE->CG/MC bridge: Box-Muller inverse-transform standard-normal pair from two uniforms.
// R2=-2 ln U1, theta=2pi U2, Z0=sqrt(R2) cos theta, Z1=sqrt(R2) sin theta.
// Population moments E[Z]=0, Var=1, Cov(Z0,Z1)=0, independent normals. Stdlib only.
// D Mt19937 stream differs from Julia MersenneTwister even at the same seed; verify
// distributional MC convergence to analytic moments, not bitwise equality.
//
// Build/run (artifacts to TEMP; toolchains on disk off the non-interactive PATH):
//   LDC : C:\Users\lagma\AppData\Local\Programs\ldc2-1.43.0-windows-x64\bin\ldc2.exe
//         -of=%TEMP%\bm.exe -od=%TEMP% ports\d\box_muller_gaussian.d  &&  %TEMP%\bm.exe
//   DMD : cmd /c "C:\D\dmd2\dmd2vars64.bat && dmd -of=%TEMP%\bm.exe -od=%TEMP% ports\d\box_muller_gaussian.d && %TEMP%\bm.exe"
import std.stdio : writeln;
import std.random : Mt19937, uniform;
import std.math : log, sqrt, cos, sin, abs;

enum TWO_PI = 6.283185307179586;

// One Box-Muller pair via inverse CDF / polar transform.
void boxMuller(double u1, double u2, ref double z0, ref double z1) {
    double r = sqrt(-2.0*log(u1));
    double th = TWO_PI*u2;
    z0 = r*cos(th);
    z1 = r*sin(th);
}

int main() {
    const size_t N = 300_000;

    Mt19937 rng;
    rng.seed(20261233u);

    // Deterministic transform check: U1=1/2 -> R2=2 ln2, U2=1/4 -> theta=pi/2.
    double zd0, zd1;
    boxMuller(0.5, 0.25, zd0, zd1);
    double z1expect = sqrt(2.0*log(2.0));

    double s0 = 0.0, s1 = 0.0, s00 = 0.0, s11 = 0.0, s01 = 0.0;
    foreach (i; 0..N) {
        double u1 = uniform(0.0, 1.0, rng);
        double u2 = uniform(0.0, 1.0, rng);
        double z0, z1;
        boxMuller(u1, u2, z0, z1);
        s0 += z0;  s1 += z1;
        s00 += z0*z0; s11 += z1*z1; s01 += z0*z1;
    }
    double m0 = s0/N, m1 = s1/N;
    double v0 = (s00 - s0*s0/N)/(N-1);
    double v1 = (s11 - s1*s1/N)/(N-1);
    double cv = (s01 - s0*s1/N)/(N-1);

    writeln("Box-Muller D port (stdlib only):");
    writeln("  N=", N, " seed=Mt19937(20261233)");
    writeln("  deterministic u=(0.5,0.25): z0=", zd0, " (~0), z1=", zd1, " (~", z1expect, " =sqrt(2ln2))");
    writeln("  MC mean=(", m0, ",", m1, ") var=(", v0, ",", v1, ") cov=", cv);
    writeln("  exact: mean 0, var 1, cov 0; Julia MC ref mean=(-0.0004,0.0000) var=(0.9965,1.0049) cov=-0.00036");

    bool ok = abs(zd0) < 1e-12
           && abs(zd1 - z1expect) < 1e-12
           && abs(m0) < 0.02 && abs(m1) < 0.02
           && abs(v0 - 1.0) < 0.03 && abs(v1 - 1.0) < 0.03
           && abs(cv) < 0.02;
    writeln(ok ? "PASS: D Box-Muller transform identity and MC moments match Julia/analytic reference"
               : "FAIL: tolerance mismatch");
    return ok ? 0 : 1;
}
