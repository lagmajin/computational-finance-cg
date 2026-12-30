// D port of experiments/acceptance_rejection_sampling_bridge.jl
// FE->CG/MC bridge: general acceptance-rejection (envelope) sampling exact moments.
// Discrete target p over 3 outcomes, uniform proposal q, envelope M=max p/q. Propose X~q,
// U~U[0,1]; accept if U <= p(X)/(M q(X)). Overall accept 1/M, accepted law = p, attempts
// Geometric(1/M) mean M. Stdlib only; deterministic double port of the Rational Julia core
// (the Julia original is exact/no-RNG; this D port likewise uses no RNG stream).
//
// Distinction: Woodcock/null-collision (ports/d/woodcock_null_collision.d) is the CONTINUOUS
// heterogeneous-volume special case (majorant sigma_bar, null events continue the same
// medium); classical acceptance-rejection DISCARDS rejected proposals and retries, and the
// accepted samples follow arbitrary target p. Importance sampling instead REWEIGHTS every
// proposal by the likelihood ratio p/(Mq) with no discard.
//
// Build/run (artifacts to TEMP; toolchains on disk off the non-interactive PATH):
//   LDC : C:\Users\lagma\AppData\Local\Programs\ldc2-1.43.0-windows-x64\bin\ldc2.exe
//         -of=%TEMP%\ar.exe -od=%TEMP% ports\d\acceptance_rejection.d && %TEMP%\ar.exe
//   DMD : cmd /c "C:\D\dmd2\dmd2vars64.bat && dmd -of=%TEMP%\ar.exe -od=%TEMP% ports\d\acceptance_rejection.d && %TEMP%\ar.exe"
import std.stdio : writeln;
import std.math : abs;

bool approx(double a, double b, double tol = 1e-12) { return abs(a-b) <= tol; }

int main() {
    // Julia Rational model: p=(1/2,1/4,1/4), q=(1/3,1/3,1/3), M=3/2. Scalar double port.
    const double p0 = 0.5, p1 = 0.25, p2 = 0.25;
    const double q  = 1.0/3.0;
    const double M  = 1.5;

    double r0 = p0/q, r1 = p1/q, r2 = p2/q;   // p/q ratios
    double a0 = r0/M, a1 = r1/M, a2 = r2/M;   // accept thresholds (p/q)/M
    double j0 = q*a0, j1 = q*a1, j2 = q*a2;   // joint accept mass q*a = p/M
    double rate = j0 + j1 + j2;               // overall acceptance = 1/M

    double meanAttempts = 1.0/rate;           // Geometric(rate) mean
    double expRejections = M - 1.0;          // mean attempts - 1 accepted

    writeln("Acceptance-rejection D port (deterministic envelope moments, stdlib only):");
    writeln("  p=(0.5,0.25,0.25) q=uniform M=1.5");
    writeln("  ratios=(", r0, ",", r1, ",", r2, ") thresholds=(", a0, ",", a1, ",", a2, ")");
    writeln("  joint q*a=(", j0, ",", j1, ",", j2, ") = p/M");
    writeln("  accept rate=", rate, " (=1/M=", 1.0/M, "), mean attempts=", meanAttempts,
            ", mean rejections=", expRejections);

    bool ok = approx(r0,1.5) && approx(r1,0.75) && approx(r2,0.75)
           && approx(M, 1.5)
           && approx(a0,1.0) && approx(a1,0.5) && approx(a2,0.5)
           && approx(M*q, p0) && (M*q >= p0) && (M*q >= p1) && (M*q >= p2)  // envelope tight at x=1
           && approx(rate, 2.0/3.0) && approx(rate, 1.0/M)
           && approx(j0, p0/M) && approx(j1, p1/M) && approx(j2, p2/M)
           && approx(j0/rate, p0) && approx(j1/rate, p1) && approx(j2/rate, p2) // accepted law = p
           && approx(meanAttempts, M) && approx(expRejections, 0.5);
    writeln(ok ? "PASS: D acceptance-rejection envelope/rate/accepted-law/geometric moments match Julia exact core"
               : "FAIL: tolerance mismatch");
    return ok ? 0 : 1;
}
