// Benchmark companion to ports/d/freeflight_collision.d (same volume collision kernel), timed reps.
// FE->CG D-port performance track: indicative compute-loop timing of the free-flight/IS hotspot.
// Stdlib only. NOTE: D Mt19937 stream differs from Julia MersenneTwister; this is wall-clock
// compute timing, NOT a bitwise/stream comparison, and not a rigorous AOT-vs-JIT study.
// Build/run (artifacts to TEMP):
//   ldc2 -of=%TEMP%\ffbench.exe -od=%TEMP% ports\d\bench_freeflight.d && %TEMP%\ffbench.exe
import std.stdio : writeln;
import std.random : Mt19937, uniform;
import std.math : log;
import std.datetime.stopwatch : StopWatch, AutoStart;

double collisionScore(ref Mt19937 rng, double sigma, double h, double D) {
    double u = uniform(0.0, 1.0, rng);
    double X = -log(u)/sigma;              // Exp(sigma) free-flight distance, inverse transform
    return (X < D) ? h/sigma : 0.0;        // Beer-Lambert threshold + IS LR T/p = 1/sigma
}

void main() {
    const double sigma = 2.0, h = 1.0, D = 1.0;
    const size_t N = 1_000_000;
    const int REPS = 5;

    Mt19937 rng;
    rng.seed(20261226u);
    double sink = 0.0;
    long best = long.max;

    foreach (rep; 0..REPS) {
        auto sw = StopWatch(AutoStart.no);
        sw.start();
        double s = 0.0;
        foreach (i; 0..N) {
            s += collisionScore(rng, sigma, h, D);
        }
        sw.stop();
        long ms = sw.peek.total!"msecs";
        if (ms < best) best = ms;
        sink += s;
        writeln("D LDC rep ", rep, " N=", N, " sum=", s, " time=", ms, " ms");
    }
    writeln("D LDC min ", best, " ms over ", REPS,
             " reps (compute-only after warmup; Mt19937 stream; checksum=", sink, ")");
}
