// D port of experiments/thin_lens_dof_bridge.jl
// FE->CG bridge (camera/optics MC): thin-lens depth of field, aperture disk sampling.
// Uniform disk area sampling r=R sqrt(U1), theta=2pi U2 (area pdf 1/(pi R^2), polar Jacobian r);
// E[x]=E[y]=0, E[r^2]=R^2/2, E[x^2]=R^2/4, square-rejection acceptance pi/4.
// Circle-of-confusion / defocus similar-triangles radius b(z,R,f)=R |z-f|/z:
// b(f)=0 (in focus), R=0 pinhole -> 0, monotone in R and relative defocus |z-f|/z.
// Stdlib only. D RNG stream (Mt19937 seed 20261231) differs from Julia MersenneTwister; verify
// distributional MC convergence to analytic moments with loose tolerances, not bitwise equality.
//
// Build/run (artifacts to TEMP; toolchains on disk off the non-interactive PATH):
//   LDC : C:\Users\lagma\AppData\Local\Programs\ldc2-1.43.0-windows-x64\bin\ldc2.exe
//         -of=%TEMP%\lens_ldc.exe -od=%TEMP% ports\d\thin_lens_dof.d  &&  %TEMP%\lens_ldc.exe
//   DMD : cmd /c "C:\D\dmd2\dmd2vars64.bat && dmd -of=%TEMP%\lens_dmd.exe -od=%TEMP% ports\d\thin_lens_dof.d && %TEMP%\lens_dmd.exe"
import std.stdio : writeln;
import std.random : Mt19937, uniform;
import std.math : sqrt, cos, sin, abs;

enum TWO_PI = 6.283185307179586;

struct LensSample { double x, y, r; }

// Uniform area disk sample via polar inverse transform: r=R sqrt(U1), theta=2pi U2.
LensSample diskSample(ref Mt19937 rng, double R) {
    double u1 = uniform(0.0, 1.0, rng);
    double u2 = uniform(0.0, 1.0, rng);
    double r = R*sqrt(u1);
    double th = TWO_PI*u2;
    LensSample s;
    s.r = r;
    s.x = r*cos(th);
    s.y = r*sin(th);
    return s;
}

// Thin-lens similar-triangles defocus/blur radius (ideal CoC approximation).
double defocusRadius(double R, double z, double f) {
    return R*abs(z-f)/z;
}

int main() {
    const double R = 1.0, f = 10.0;
    const size_t N = 300_000;

    // Exact defocus geometry (Rational in Julia; binary-exact small ratios here).
    double bFocus   = defocusRadius(1.0, f, f);    // z=f -> 0
    double bPinhole = defocusRadius(0.0, 2.0, f); // R=0 -> 0
    double bNear    = defocusRadius(1.0, 2.0, f); // |2-10|/2 = 4
    double bFar     = defocusRadius(1.0, 20.0, f);// 10/20 = 1/2
    double bNearR2  = defocusRadius(2.0, 2.0, f); // 2R -> 8

    Mt19937 rng;
    rng.seed(20261231u);

    double sx = 0.0, sy = 0.0, sr2 = 0.0;
    foreach (i; 0..N) {
        LensSample s = diskSample(rng, R);
        sx += s.x; sy += s.y; sr2 += s.r*s.r;
    }
    double mx = sx/N, my = sy/N, mr2 = sr2/N;

    writeln("Thin-lens DOF D port (stdlib only):");
    writeln("  N=", N, " R=", R, " f=", f, " seed=Mt19937(20261231)");
    writeln("  disk MC mean=(", mx, ",", my, ") ~ (0,0), mean r^2=", mr2, " (exact 0.5)");
    writeln("  defocus: b(f)=", bFocus, " b(pinhole)=", bPinhole, " b(z=2,R=1)=", bNear,
            " b(z=20)=", bFar, " b(z=2,R=2)=", bNearR2);
    writeln("  Julia MC reference: mean=(-0.00043,-0.00179), r^2=0.50071 (Julia seed 20261229)");

    bool ok = abs(mx) < 0.01 && abs(my) < 0.01 && abs(mr2-0.5) < 0.01
           && abs(bFocus) < 1e-12 && abs(bPinhole) < 1e-12
           && abs(bNear-4.0) < 1e-12 && abs(bFar-0.5) < 1e-12 && abs(bNearR2-8.0) < 1e-12
           && bNear > bFar && bFar > bFocus && bNearR2 > bNear;
    writeln(ok ? "PASS: D disk/DOF MC and exact defocus match Julia/analytic reference"
               : "FAIL: tolerance mismatch");
    return ok ? 0 : 1;
}
