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
// A receiver's wire delay and transition can come from different
// inputs to the driver. Keep the first arc on a tie in both sweeps.
struct WireEnvelope {
    int delay=-1, transition=-1;
    Result value{};
    RC_INLINE void offer(int id, Result v, bool early) {
        if(delay<0 || (early?v.delay<value.delay:v.delay>value.delay)) {
            value.delay=v.delay;delay=id;
        }
        if(transition<0 || (early?v.slew<value.slew:v.slew>value.slew)) {
            value.slew=v.slew;transition=id;
        }
    }
};
struct Poles {
    double slow, fast, slow_weight;
};
struct Drive {
    Poles poles;
    double width, midpoint, upper, start;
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
// Solve simultaneously for ramp onset, width and effective capacitance.
// Two crossing equations constrain the ramp; the third matches the charge
// drawn from the RC pi network over the characterized transition.
struct CrossingEquation { double error, onset, width, cap; };
RC_INLINE double model_exp(double x) {
    if (x > 12.) return 0.;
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
// Use the same exponential approximation in the charge fit and the
// waveform. It is not multiplicative, so evaluate the two ends of the
// ramp separately, including in the tail after the ramp has ended.
RC_INLINE Result ramp(double t, double w, double tau) {
    if (tau <= 1e-12)
        return {fmin(t / w, 1.), t < w ? 1. / w : 0.};
    double e = model_exp(t / tau);
    double f = t > w ? model_exp((t - w) / tau) : 1.;
    double slope = (f - e) / w;
    return {fmin(t / w, 1.) - tau * slope, slope};
}

// Cascading a receiver pole gives a divided difference. At coincident
// poles use the derivative of tau * ramp(t,w,tau), not a perturbed pole.
RC_INLINE Result cascade(Result a, Result b, double tau, double sink, double t, double w) {
    double gap = tau - sink;
    if (fabs(gap) < 1e-7 * sink) {
        double x = t / sink, y = fmax(0., (t - w) / sink);
        double de = x <= 12. ? x * model_exp(x) / (1. - x / 4096.) : 0.;
        double df = y <= 12. ? y * model_exp(y) / (1. - y / 4096.) : 0.;
        double slope = b.slew + (df - de) / w;
        return {b.delay - sink * slope, slope};
    }
    double k = tau / gap;
    return {b.delay + k * (a.delay - b.delay), b.slew + k * (a.slew - b.slew)};
}

template<bool Receiver>
RC_INLINE Result waveform(const Drive &d, double t, double sink) {
    auto a = ramp(t, d.width, d.poles.slow);
    auto b = ramp(t, d.width, d.poles.fast);
    if (Receiver) {
        auto load = ramp(t, d.width, sink);
        a = cascade(a, load, d.poles.slow, sink, t, d.width);
        b = cascade(b, load, d.poles.fast, sink, t, d.width);
    }
    return {b.delay + d.poles.slow_weight * (a.delay - b.delay),
            b.slew + d.poles.slow_weight * (a.slew - b.slew)};
}

// Bracketed Newton search. The DMP stopping test uses time from the input
// reference crossing, even though the waveform is evaluated from ramp onset.
template<bool Receiver>
RC_INLINE double crossing(const Drive &d, double sink, double target, double lo, double hi) {
    double t = .5 * (lo + hi), step = hi - lo, previous = step;
    auto v = waveform<Receiver>(d, t, sink);
    for (int i = 0; i < 20; ++i) {
        double residual = v.delay - target;
        bool bisect = v.slew <= 0. || fabs(2. * residual) > fabs(previous * v.slew)
                   || residual < (t - hi) * v.slew || residual > (t - lo) * v.slew;
        previous = step;
        step = bisect ? .5 * (hi - lo) : residual / v.slew;
        t = bisect ? lo + step : t - step;
        if (fabs(step) <= .01 * fabs(t + d.start)) return t;
        v = waveform<Receiver>(d, t, sink);
        if (v.delay < target) lo = t;
        else hi = t;
    }
    return NAN;
}

template<bool Receiver>
RC_INLINE Result crossings(const Drive &d, double sink, double lo, double mid, double hi, double derate) {
    double end = d.upper + 2. * sink;
    if (waveform<Receiver>(d, end, sink).delay < hi) return {NAN, NAN};
    double center = crossing<Receiver>(d, sink, mid, 0., end);
    double low = crossing<Receiver>(d, sink, lo, 0., center);
    double high = crossing<Receiver>(d, sink, hi, center, end);
    return {center, (high - low) / derate};
}

// Gate provides independent delay/slew table lookups at the specified load.
template <class Gate>
RC_INLINE Result cell(Gate gate, double total, double remote, double resistance, double lo, double mid,
                      double hi, double derate, Drive &drive) {
    drive.width = 0.;
    Result nominal = gate(total);
    if (total <= 0. || remote < .001 * (total - remote) || resistance <= 0. || nominal.slew <= 0.)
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
    } else {
        // With negligible near capacitance, only onset and width are unknown.
        cap = remote;
        auto g = gate(cap);
        double tau = rd * cap, span = g.slew * derate / (hi - lo);
        w = span;
        start = g.delay + log(1. - mid) * tau - mid * w;
        for (int i = 0; i < 100; ++i) {
            auto a = crossing_eq(g.delay - start - (mid - lo) * span, w, tau, rd, lo);
            auto b = crossing_eq(g.delay - start, w, tau, rd, mid);
            double det = a.onset * b.width - b.onset * a.width;
            if (det == 0.) return g;
            double ds = (b.error * a.width - a.error * b.width) / det;
            double dw = (a.error * b.onset - b.error * a.onset) / det;
            bool done = fabs(ds) <= .01 * fabs(start) && fabs(dw) <= .01 * w;
            start += ds;
            w += dw;
            if (!(w > 0.)) return g;
            if (done) break;
            if (i == 99) return g;
        }
        poles = {cap * (rd + resistance), 0., rd / (rd + resistance)};
    }
    Result g=gate(cap);
    Drive candidate{poles, w, 0., w + 2. * total * (rd + resistance), start};
    auto vo = crossings<false>(candidate, 0., lo, mid, hi, derate);
    if (!std::isfinite(vo.slew) || !std::isfinite(vo.delay)) return g;
    candidate.midpoint = vo.delay;
    drive = candidate;
    return {near < .001 * remote ? start + vo.delay : g.delay, vo.slew};
}

RC_INLINE Result wire(double slew, double elmore, double lo, double mid, double hi, double derate, bool port,
                      const Drive &drive) {
    if (port)
        return {-log(1. - mid) * elmore, slew + elmore * log((1. - lo) / (1. - hi)) / derate};
    if (drive.width == 0. || elmore <= .001 * slew || elmore <= 0.)
        return {elmore, slew};
    auto vl = crossings<true>(drive, elmore, lo, mid, hi, derate);
    if (!std::isfinite(vl.slew) || !std::isfinite(vl.delay)) return {elmore, slew};
    double delay = vl.delay - drive.midpoint;
    return {delay < 0. ? elmore : delay, fmax(slew, vl.slew)};
}
} // namespace rcmodel
#undef RC_INLINE
