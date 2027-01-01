// D port of experiments/halton_radical_inverse_bridge.jl
// QMC low-discrepancy radical-inverse / Halton sequence: exact digit reversal, base-power
// permutation property, and grid x^2 mean. Deterministic, no RNG, stdlib only.
//
// Build/run (artifacts to TEMP; LDC resolved by glob because the versioned folder may change):
//   $ldc = (Get-ChildItem 'C:\Users\lagma\AppData\Local\Programs\ldc2-*\bin\ldc2.exe' |
//           Select-Object -First 1).FullName
//   & $ldc -of=$env:TEMP\halton_ldc.exe -od=$env:TEMP ports\d\halton_radical_inverse.d
//   & $env:TEMP\halton_ldc.exe
import std.stdio : writeln;
import std.math : abs;
import std.algorithm : sort;

bool approx(double a, double b, double tol = 1e-12) { return abs(a - b) <= tol; }

double radicalInverse(int n, int base) {
    double result = 0.0;
    double place = 1.0 / base;
    int m = n;
    while (m > 0) {
        int digit = m % base;
        result += digit * place;
        place /= base;
        m /= base;
    }
    return result;
}

int main() {
    bool ok = true;

    // Base 2 (van der Corput), n=1..8: 1/2,1/4,3/4,1/8,5/8,3/8,7/8,1/16.
    double[8] e2 = [0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0625];
    foreach (i; 0 .. 8)
        if (!approx(radicalInverse(i + 1, 2), e2[i])) ok = false;

    // Base 3, n=1..8: 1/3,2/3,1/9,4/9,7/9,2/9,5/9,8/9.
    double[8] e3 = [1.0/3, 2.0/3, 1.0/9, 4.0/9, 7.0/9, 2.0/9, 5.0/9, 8.0/9];
    foreach (i; 0 .. 8)
        if (!approx(radicalInverse(i + 1, 3), e3[i])) ok = false;

    // Base-power permutation: for N=8=2^3, sorted phi2(n), n=0..7 equals k/8.
    enum N = 8;
    double[] v = new double[](N);
    foreach (n; 0 .. N) v[n] = radicalInverse(n, 2);
    sort(v);
    foreach (k; 0 .. N)
        if (!approx(v[k], k / 8.0)) ok = false;

    // Grid quadrature mean of x^2 over n=0..15 (N=16) equals 155/512.
    double s = 0.0;
    foreach (n; 0 .. 16) {
        double x = radicalInverse(n, 2);
        s += x * x;
    }
    double mean = s / 16.0;
    if (!approx(mean, 155.0 / 512.0)) ok = false;

    // First 2D Halton point (base 2, base 3) at n=1 is (1/2, 1/3).
    if (!approx(radicalInverse(1, 2), 0.5)) ok = false;
    if (!approx(radicalInverse(1, 3), 1.0 / 3.0)) ok = false;

    writeln("Halton radical-inverse D port (deterministic, stdlib only):");
    writeln("  phi2(1..4)=(", radicalInverse(1,2), ",", radicalInverse(2,2), ",",
             radicalInverse(3,2), ",", radicalInverse(4,2), ")");
    writeln("  N=16 grid mean x^2=", mean, " expected ", 155.0/512.0);
    writeln(ok ? "PASS: D radical-inverse digits / base-power permutation / grid mean match Julia exact core"
               : "FAIL: tolerance mismatch");
    return ok ? 0 : 1;
}
