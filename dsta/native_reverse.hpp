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
};
struct ReverseSeed { int pin,rank; double weight; };
extern "C" int dsta_seed(int,const ReverseSeed*,int,double*,double*);
extern "C" int dsta_reverse_level(ReverseView,int,int,double*,double*,double*,double*);

struct DeviceUpdate { int64_t index;double value; };
extern "C" int dsta_update_values(int,const DeviceUpdate*,double*);
