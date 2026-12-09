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
// A symmetric step can straddle a DMP convergence/fallback boundary. Compare
// the two local slopes and contract the stencil before differentiating that jump.
template<class Evaluate>
RC_INLINE Result local_partial(Evaluate eval,Result nominal,double step,double room) {
    Result right{};
    for(int i=0;i<5;i++) {
        double minus=fmin(step,fmax(0.,room));
        auto plus=eval(step);
        right={(plus.delay-nominal.delay)/step,(plus.slew-nominal.slew)/step};
        if(minus==0.) return right;
        auto lower=eval(-minus);
        Result left{(nominal.delay-lower.delay)/minus,(nominal.slew-lower.slew)/minus};
        bool smooth=fabs(left.delay-right.delay)<=.001*fmax(1.,fmax(fabs(left.delay),fabs(right.delay))) &&
                    fabs(left.slew-right.slew)<=.001*fmax(1.,fmax(fabs(left.slew),fabs(right.slew)));
        if(smooth) return {(plus.delay-lower.delay)/(step+minus),(plus.slew-lower.slew)/(step+minus)};
        step*=.2;
    }
    // At an unresolved kink use the increasing-coordinate one-sided derivative.
    return right;
}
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
// Solve simultaneously for ramp onset, width and effective capacitance.
// Two crossing equations constrain the ramp; the third matches the charge
// drawn from the RC pi network over the characterized transition.
struct CrossingEquation { double error, onset, width, cap; };
RC_INLINE double model_exp(double x) {
    if (x >= 12.) return 0.;
    double y=1.-x/4096.;
    for (int i=0;i<12;++i) y*=y;
    return y;
}
RC_INLINE double integral_model(double t,double tau) {
    return t<=0.?0.:t-tau*(1.-model_exp(t/tau));
}
RC_INLINE CrossingEquation crossing_eq(double t,double width,double tau,double rd,double target) {
    if(t<=0.) return {-target,0.,0.,0.};
    const double u=fmax(0.,t-width);
    const double e=model_exp(t/tau), f=u>0.?model_exp(u/tau):1.;
    const double a=t-tau*(1.-e), b=u-tau*(1.-f);
    const double y=(a-b)/width;
    return {y-target,(e-f)/width,(-(a+b)/width + 1.-f)/width,
            rd*((1.+t/tau)*e-(1.+u/tau)*f)/width};
}
template<class Gate>
RC_INLINE bool fit_pi(Gate gate, double total,double rd,double slow,double fast,double qslow,
                      double lo,double mid,double hi,double derate,double &c,double &w,double &start) {
    Result g=gate(c);
    w=g.slew*derate/(hi-lo);
    start=g.delay+log(1.-mid)*rd*c-mid*w;
    for(int i=0;i<100;++i) {
        if(!(w>0. && c>0. && c<=total)) return false;
        g=gate(c);
        const double span=g.slew*derate/(hi-lo);
        if(!(span>0.)) return false;
        const double tau=rd*c;
        const auto a=crossing_eq(g.delay-start-(mid-lo)*span,w,tau,rd,lo);
        const auto b=crossing_eq(g.delay-start,w,tau,rd,mid);
        auto charge=[&](double t) {
            return qslow*integral_model(t,slow)+(total-qslow)*integral_model(t,fast)-c*integral_model(t,tau);
        };
        double t=fmin(span,1.4*w), residual=charge(t)/(w*t);
        double e=model_exp(w/tau);
        double slope=qslow*(1.-model_exp(w/slow))+(total-qslow)*(1.-model_exp(w/fast))-c*(1.-e);
        double jw=(slope-2.*charge(w)/w)/(w*w), jc=(2.*tau*(1.-e)-w*(1.+e))/(w*w);
        double m=a.width*b.onset-b.width*a.onset, n=a.cap*b.onset-b.cap*a.onset;
        double determinant=m*jc-n*jw;
        if(!(fabs(determinant)>1e-48) || a.onset==0.) return false;
        double rhs=b.error*a.onset-a.error*b.onset;
        double dw=(rhs*jc+n*residual)/determinant, dc=(-m*residual-rhs*jw)/determinant;
        double ds=(-a.error-a.width*dw-a.cap*dc)/a.onset;
        bool done=fabs(ds)<=.01*fabs(start) && fabs(dw)<=.01*w && fabs(dc)<=.01*c;
        c+=dc; w+=dw; start+=ds;
        if(done) return c>0. && w>0.;
    }
    return false;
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
    double start=0.;
    if (near >= .001 * remote) {
        if(!fit_pi(gate,total,rd,slow,fast,qslow,lo,mid,hi,derate,cap,w,start)) {
            cap=near;
            if(!fit_pi(gate,total,rd,slow,fast,qslow,lo,mid,hi,derate,cap,w,start)) return nominal;
        }
    } else if(!match_ramp(nominal.slew*derate,rd*total,lo,mid,hi,w)) return nominal;
    Result g=gate(cap);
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
