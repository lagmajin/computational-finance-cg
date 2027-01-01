// D port of experiments/ray_sphere_intersection_bridge.jl
// First ray-geometry hot loop in ports/d: ray-sphere quadratic intersection, nearest positive
// root, normal/reflection, plus a deterministic 5x5 parallel-ray bundle (no RNG) that exercises
// the per-ray hit loop and checks every hit lies on the sphere. Stdlib only.
//
// Build/run (artifacts to TEMP; LDC resolved by glob):
//   $ldc = (Get-ChildItem 'C:\Users\lagma\AppData\Local\Programs\ldc2-*\bin\ldc2.exe' |
//           Select-Object -First 1).FullName
//   & $ldc -O3 -release -of=$env:TEMP\ray_sphere_ldc.exe -od=$env:TEMP ports\d\ray_sphere_hit.d
//   & $env:TEMP\ray_sphere_ldc.exe
import std.stdio : writeln;
import std.math : sqrt, abs;

bool approx(double a, double b, double tol = 1e-9) { return abs(a - b) <= tol; }

struct V3 { double x, y, z; }
V3 add(V3 a, V3 b) { return V3(a.x+b.x, a.y+b.y, a.z+b.z); }
V3 sub(V3 a, V3 b) { return V3(a.x-b.x, a.y-b.y, a.z-b.z); }
V3 scl(V3 a, double s) { return V3(a.x*s, a.y*s, a.z*s); }
double dot(V3 a, V3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
double len(V3 a) { return sqrt(dot(a, a)); }

struct Hit { bool hit; double t; double disc; }

Hit raySphere(V3 o, V3 d, V3 c, double R) {
    V3 oc = sub(o, c);
    double a = dot(d, d);
    double b = 2.0 * dot(oc, d);
    double cc = dot(oc, oc) - R*R;
    double disc = b*b - 4.0*a*cc;
    if (disc < 0.0) return Hit(false, 0.0, disc);
    double sq = sqrt(disc > 0.0 ? disc : 0.0);
    double t1 = (-b - sq) / (2.0*a);
    double t2 = (-b + sq) / (2.0*a);
    bool found = false;
    double best = 0.0;
    if (t1 > 1e-10) { best = t1; found = true; }
    if (t2 > 1e-10 && (!found || t2 < best)) { best = t2; found = true; }
    if (!found) return Hit(false, 0.0, disc);
    return Hit(true, best, disc);
}

V3 pointAt(V3 o, V3 d, double t) { return add(o, scl(d, t)); }
V3 normalAt(V3 p, V3 c, double R) { return scl(sub(p, c), 1.0/R); }
V3 reflectDir(V3 d, V3 n) { return sub(d, scl(n, 2.0*dot(d, n))); }

int main() {
    bool ok = true;
    V3 C = V3(0,0,0);
    double R = 2.0;
    V3 DZ = V3(0,0,1);

    // 1) Front hit: t=4, disc=16, P=(0,0,-2), n=(0,0,-1), reflect=(0,0,-1).
    Hit h1 = raySphere(V3(0,0,-6), DZ, C, R);
    if (!h1.hit || !approx(h1.t, 4.0) || !approx(h1.disc, 16.0, 1e-12)) ok = false;
    V3 p1 = pointAt(V3(0,0,-6), DZ, h1.t);
    V3 n1 = normalAt(p1, C, R);
    V3 r1 = reflectDir(DZ, n1);
    if (!approx(p1.x,0) || !approx(p1.y,0) || !approx(p1.z,-2)) ok = false;
    if (!approx(n1.z,-1) || !approx(r1.z,-1)) ok = false;

    // 2) Miss offset x=5: disc=-84.
    Hit h2 = raySphere(V3(5,0,-6), DZ, C, R);
    if (h2.hit || !approx(h2.disc, -84.0, 1e-12)) ok = false;

    // 3) Tangent x=2: disc=0, t=6.
    Hit h3 = raySphere(V3(2,0,-6), DZ, C, R);
    if (!h3.hit || !approx(h3.t, 6.0, 1e-8) || !approx(h3.disc, 0.0, 1e-8)) ok = false;

    // 4) Inside (origin center): forward exit t=2.
    Hit h4 = raySphere(V3(0,0,0), DZ, C, R);
    if (!h4.hit || !approx(h4.t, 2.0)) ok = false;

    // 5) Ray pointing away -z from z=-6: disc=16 but no positive root.
    Hit h5 = raySphere(V3(0,0,-6), V3(0,0,-1), C, R);
    if (h5.hit || !approx(h5.disc, 16.0, 1e-12)) ok = false;

    // Deterministic 5x5 bundle of +z rays at x,y in {-2..2}: 13 hit the R=2 sphere.
    int hits = 0;
    double checksum = 0.0;
    foreach (ix; -2 .. 3) {
        foreach (iy; -2 .. 3) {
            V3 o = V3(cast(double)ix, cast(double)iy, -6.0);
            Hit h = raySphere(o, DZ, C, R);
            if (h.hit) {
                ++hits;
                checksum += h.t;
                V3 p = pointAt(o, DZ, h.t);
                if (!approx(len(sub(p, C)), R, 1e-8)) ok = false;  // hit point on sphere
                if (h.t <= 0.0) ok = false;
            }
        }
    }
    if (hits != 13) ok = false;

    writeln("Ray-sphere D port (deterministic, stdlib only):");
    writeln("  front t=", h1.t, " disc=", h1.disc, " reflect z=", r1.z);
    writeln("  miss disc=", h2.disc, " tangent t=", h3.t, " inside t=", h4.t);
    writeln("  bundle 5x5 hits=", hits, "/25 (expected 13), checksum t=", checksum);
    writeln(ok ? "PASS: D ray-sphere roots/discriminant/normal/reflection/bundle match Julia core"
               : "FAIL: mismatch");
    return ok ? 0 : 1;
}
