// Ramp response of a moment-matched RC pi load. Times are ps, capacitances
// fF and resistances kOhm, so a resistance-capacitance product is in ps.
#pragma once
#include <cmath>
#ifdef __CUDACC__
#define RC_INLINE __host__ __device__ __forceinline__
#else
#define RC_INLINE inline
#endif
namespace rcmodel {
struct Result {
    double delay, slew;
};
struct Poles {
    double slow, fast, slow_weight;
};
struct Drive {
    Poles poles;
    double width, midpoint, upper;
};
RC_INLINE double decay(double x) { return x > 36. ? 0. : exp(-x); }
RC_INLINE double step(double x) { return x < 1e-4 ? x * (1. - .5 * x + x * x / 6.) : 1. - decay(x); }
// Integral of the step response. Use the series near the origin.
RC_INLINE double integrated(double t, double tau) {
    if (t <= 0.)
        return 0.;
    if (tau <= 1e-12)
        return t;
    double x = t / tau;
    return x < 1e-3 ? t * x * (.5 - x / 6. + x * x / 24.) : t - tau * step(x);
}
// Return voltage and dV/dt for a unit ramp of width w and one real pole.
RC_INLINE Result voltage(double t, double w, double tau) {
    if (t <= 0.)
        return {0., 0.};
    if (tau < 1e-10)
        return {fmin(t / w, 1.), t < w ? 1. / w : 0.};
    if (t < w)
        return {integrated(t, tau) / w, step(t / tau) / w};
    double slope = step(w / tau) * decay((t - w) / tau) / w;
    return {1. - tau * slope, slope};
}
RC_INLINE double single_cross(double v, double w, double tau) {
    if (tau <= 1e-10)
        return w * v;
    double end = tau * step(w / tau) / w;
    if (v >= 1. - end)
        return w + tau * log(end / (1. - v));
    double t = fmin(w, v * w + fmin(tau, sqrt(2. * v * w * tau)));
    for (int i = 0; i < 4; i++) {
        Result a = voltage(t, w, tau);
        t -= (a.delay - v) / fmax(a.slew, 1e-16);
    }
    return t;
}
RC_INLINE double slope_w(double v, double w, double t, double tau) {
    if (tau < 1e-10)
        return v;
    if (t < w)
        return v / fmax(step(t / tau), 1e-12);
    double x = w / tau;
    return x < 1e-3 ? .5 + x / 12. : 1. / step(x) - 1. / x;
}
RC_INLINE bool match_ramp(double slew, double tau, double lo, double mid, double hi, double &w) {
    double target = slew * (mid - lo) / (hi - lo);
    if (target <= tau * log((1. - lo) / (1. - mid)) || slew <= 0.)
        return false;
    w = slew / (hi - lo);
    for (int i = 0; i < 6; i++) {
        double a = single_cross(lo, w, tau), b = single_cross(mid, w, tau);
        double error = b - a - target;
        if (fabs(error) < 1e-4 * fmax(slew, .01))
            return true;
        double derivative = slope_w(mid, w, b, tau) - slope_w(lo, w, a, tau);
        if (derivative <= 1e-6) {
            w *= 1.4;
            continue;
        }
        w = fmax(w * .5, w - error / derivative);
    }
    return fabs(single_cross(mid, w, tau) - single_cross(lo, w, tau) - target) < .01 * fmax(slew, .01);
}
RC_INLINE double pi_cross(const Poles &p, double v, double w) {
    double lower = 0., upper = w + 6. * p.slow;
    double t = single_cross(v, w, p.fast + p.slow_weight * (p.slow - p.fast));
    for (int i = 0; i < 10; i++) {
        Result a = voltage(t, w, p.slow), b = voltage(t, w, p.fast);
        double residual = b.delay + p.slow_weight * (a.delay - b.delay) - v;
        if (fabs(residual) < 3e-6)
            break;
        if (residual > 0.)
            upper = t;
        else
            lower = t;
        double slope = b.slew + p.slow_weight * (a.slew - b.slew);
        double next = t - residual / fmax(slope, 1e-15);
        t = (next > lower && next < upper) ? next : .5 * (lower + upper);
    }
    return t;
}
// Gate provides independent delay/slew table lookups at the specified load.
template <class Gate>
RC_INLINE Result cell(Gate gate, double total, double remote, double resistance, double lo, double mid,
                      double hi, double derate, Drive &drive) {
    drive.width = 0.;
    Result nominal = gate(total);
    if (total <= 0. || remote < .001 * total || resistance <= 0. || nominal.slew <= 0.)
        return nominal;
    double rd = -log(mid) * fabs(gate(total + 1.).delay - nominal.delay);
    if (rd < 1e-5 || resistance < .001 * rd)
        return nominal;
    double near = fmax(0., total - remote), line = resistance * remote;
    double sum = rd * total + line;
    double slow = .5 * (sum + sqrt(fmax(0., sum * sum - 4. * rd * near * line)));
    double fast = rd * near * line / slow, spread = slow - fast;
    if (spread <= 1e-10)
        return nominal;
    Poles poles{slow, fast, (slow - line) / spread};
    double qslow = near * poles.slow_weight + remote * slow / spread;
    double cap = total, w = 0.;
    // Match the integrated input charge to the charge on a single effective
    // capacitance over the transition. Re-evaluate the NLDM at each iterate.
    for (int i = 0; i < 7; i++) {
        Result g = gate(cap);
        if (!match_ramp(g.slew * derate, rd * cap, lo, mid, hi, w)) {
            if (i == 0 && near > .001 * remote) {
                cap = near;
                continue;
            }
            return nominal;
        }
        if (near < .001 * remote)
            break;
        double t = fmin(g.slew * derate / (hi - lo), 1.4 * w);
        double q = qslow * integrated(t, slow) + (total - qslow) * integrated(t, fast);
        double x = t / (rd * fmax(cap, 1e-12)), s = step(x);
        double residual = cap * integrated(t, rd * cap) - q;
        double deriv = t * (1. + decay(x)) - 2. * rd * cap * s;
        if (deriv < 1e-12 || !(deriv == deriv))
            return nominal;
        double next = fmin(total, fmax(near, cap - residual / deriv));
        if (fabs(next - cap) < .001 * fmax(total, .01)) {
            cap = next;
            break;
        }
        cap = next;
    }
    Result g = gate(cap);
    if (!match_ramp(g.slew * derate, rd * cap, lo, mid, hi, w))
        return nominal;
    // A ramp outside the DMP driver search interval uses its table slew at
    // Ceff. A failed load crossing separately falls back at that receiver.
    double upper=w+2.*total*(rd+resistance);
    double high=pi_cross(poles, hi, w);
    if (high>upper) return g;
    double slew = (high - pi_cross(poles, lo, w)) / derate;
    drive = {poles, w, pi_cross(poles, mid, w), upper};
    return {g.delay, slew};
}
// At a receiver the driver waveform is filtered by a pole with time
// constant equal to that sink's Elmore delay. Use divided differences of
// the single-pole response (with its continuous limit for coincident poles).
RC_INLINE Result cascaded(double t, double w, double tau, double e, Result ve) {
    if (fabs(tau - e) < 1e-5 * e)
        tau = e * (1. + 1e-5);
    Result a = voltage(t, w, tau);
    double factor = tau / (tau - e);
    return {ve.delay + factor * (a.delay - ve.delay), ve.slew + factor * (a.slew - ve.slew)};
}
RC_INLINE double sink_cross(const Drive &d, double v, double e) {
    const auto &p = d.poles;
    double w = d.width, lower = 0., upper = w + 10. * (p.slow + e);
    double t = single_cross(v, w, e + p.fast + p.slow_weight * (p.slow - p.fast));
    for (int i = 0; i < 10; i++) {
        Result ve = voltage(t, w, e);
        Result a = cascaded(t, w, p.slow, e, ve), b = cascaded(t, w, p.fast, e, ve);
        double residual = b.delay + p.slow_weight * (a.delay - b.delay) - v;
        if (fabs(residual) < 2e-7)
            break;
        if (residual > 0.)
            upper = t;
        else
            lower = t;
        double slope = b.slew + p.slow_weight * (a.slew - b.slew);
        double next = t - residual / fmax(slope, 1e-15);
        t = (next > lower && next < upper) ? next : .5 * (lower + upper);
    }
    return t;
}
RC_INLINE Result wire(double slew, double elmore, double lo, double mid, double hi, double derate, bool port,
                      const Drive &drive) {
    if (port)
        return {-log(1. - mid) * elmore, slew + elmore * log((1. - lo) / (1. - hi)) / derate};
    if (drive.width == 0. || elmore <= .001 * slew || elmore <= 0.)
        return {elmore, slew};
    double high=sink_cross(drive,hi,elmore);
    if (high>drive.upper+2.*elmore) return {elmore,slew};
    double delay = sink_cross(drive, mid, elmore) - drive.midpoint;
    return {delay < 0. ? elmore : delay,
            fmax(slew, (high - sink_cross(drive, lo, elmore)) / derate)};
}
} // namespace rcmodel
#undef RC_INLINE
