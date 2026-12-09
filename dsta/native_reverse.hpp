// Device views for the physical data-path pullback. All indices refer to one packed phase.
#pragma once
#include <cstdint>
struct LocalPartial { double slew,cap,dx_delay,dx_slew,dy_delay,dy_slew; int gate; };
struct ReverseView {
    const int64_t *nodes,*row,*edges,*sizes,*tags;
    const double *wire,*xs,*ys,*zs,*caps,*shift,*at,*extra,*slew;
    const void* samples;
    const int* slew_parent;
    int width,cols,nets,nx,ny,mode;
    LocalPartial* partial;
    const int* electric_slots;
    int *partial_slots,*partial_used;int partial_capacity;
    const int* pred;
};
struct ReverseSeed { int pin,rank; double weight; };
extern "C" int dsta_seed(int,const ReverseSeed*,int,double*,double*);
extern "C" int dsta_reverse_level(ReverseView,int,int,int,double*,double*,double*,double*);

struct DeviceUpdate { int64_t index;double value; };
extern "C" int dsta_update_values(int,const DeviceUpdate*,double*);

struct EndpointOp {
    int pin,index,table;
    double capture,span,slew,margin,open,window;
};
struct CheckBank {
    const double *xs,*ys,*zs;
    const int64_t* sizes;
    int nx,ny,cols;
    double unc,in_budget,out_reg,out_pi;
};
extern "C" int dsta_score(int,int,int,const EndpointOp*,CheckBank,const double*,const double*,const double*,double*);
extern "C" int dsta_objectives(int,const double*,double*);

struct ElectricView {
    const int64_t* arcs;const double *wire,*xs,*ys,*zs;const int64_t* sizes;const double* cap;
    const int64_t *nodes,*row;const int* dst;
    double *ls,*es;void *lw,*ew,*samples;int* parent;const unsigned char* skip;int nx,ny,nets;
};
extern "C" int dsta_electric_level(ElectricView,int,const int*,int,const int64_t*);
