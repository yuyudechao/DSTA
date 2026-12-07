#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include "rc_waveform.hpp"

// One thread owns a destination RF pin and one early/late lane. Single-owner
// reductions require no atomics; dependent levels share the same CUDA stream.
using Index = int64_t;
__device__ double lookup(Index t,double slew,double cap,const double* xs,const double* ys,
                         const double* zs,const Index* sizes,int nx,int ny,bool signed_delay=false) {
    const double* x=xs+t*nx;
    const double* y=ys+t*ny;
    int i=0,j=0;
    while(i<sizes[2*t] && slew>=x[i+1]) ++i;
    while(j<sizes[2*t+1] && cap>=y[j+1]) ++j;
    const double u=(slew-x[i])/(x[i+1]-x[i]), v=(cap-y[j])/(y[j+1]-y[j]);
    const double* z=zs+(t*nx+i)*ny+j;
    const double left=z[0]+(z[1]-z[0])*v, right=z[ny]+(z[ny+1]-z[ny])*v;
    double value=left+(right-left)*u;return signed_delay?value:fmax(0.,value);
}
__device__ double extreme(double a,double b,bool late) {return late?fmax(a,b):fmin(a,b);}
// Keep one extremal arrival per distinct launch clock. Break equal times by
// clock ID so the CPU, CUDA, and gradient paths make the same cutoff decision.
template<int K>
__device__ void offer(double (&times)[K], Index (&ids)[K], double t, Index id, bool late) {
    if (!isfinite(t)) return;
    const Index inserted=id;
    #pragma unroll
    for (int j=0; j<K; ++j) {
        const Index old_id=ids[j];
        const double old=times[j];
        if ((late?t>old:t<old) || (t==old && id<old_id)) {
            times[j]=t; ids[j]=id;
            t=old; id=old_id;
        }
        if (old_id==inserted || old_id<0) break;
    }
}
// Store each input arc's driver waveform separately. OpenSTA merges the
// extreme wire delay and load slew independently at each receiver.
struct ArcSample {
    rcmodel::Result value;
    rcmodel::Drive drive;
};
__global__ void sample_values(size_t n,const ArcSample* samples,rcmodel::Result* values) {
    size_t e=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(e<n) values[e]=samples[e].value;
}
extern "C" int dsta_sample_values(size_t edges,const void* samples,rcmodel::Result* out) {
    if(edges) sample_values<<<(2*edges+255)/256,256>>>(2*edges,static_cast<const ArcSample*>(samples),out);
    return cudaGetLastError();
}
__global__ void electrical(int first, int count, int nx, int ny, int budget, int nets,
                           const int* dst, const int* slot, const Index* row, const Index* arcs,
                           const double* wires, const double* xs, const double* ys, const double* zs,
                           const Index* sizes, const double* caps, const double* la, const double* ea,
                           const double* ls, const double* es, ArcSample* samples,
                           const rcmodel::Drive* lw, const rcmodel::Drive* ew, bool merge) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=2*count) return;
    int mode=i&1, e=first+i/2, rf=dst[e]&1;
    const Index* arc=arcs+6LL*e;
    int src=arc[0], net=arc[1], cols=(!mode && (budget&1))?3:1;
    const double* at=(mode?ea:la)+cols*src;
    ArcSample& sample=samples[2LL*e+mode];
    if(!isfinite(at[0]) && (cols==1 || (!isfinite(at[1]) && !isfinite(at[2])))) {
        sample.value={0., NAN};
        return;
    }
    double slew=(mode?es:ls)[src];
    int lane=(2*mode+rf)*nets+net;
    const double* th=caps+(12+4*rf)*nets+net;
    if(arc[2]>=0) {
        auto gate=[&](double c) {return rcmodel::Result{
            lookup(arc[2],slew,c,xs,ys,zs,sizes,nx,ny,true),
            lookup(arc[3],slew,c,xs,ys,zs,sizes,nx,ny)};};
        sample.drive={};
        sample.value=rcmodel::cell(gate,caps[lane],caps[4*nets+lane],caps[8*nets+lane],
                                   th[0],th[nets],th[2*nets],th[3*nets],sample.drive);
    } else {
        const double* wire=wires+4LL*e;
        auto load=[&](double transition, const rcmodel::Drive& drive) {
            auto v=rcmodel::wire(transition,wire[mode],th[0],th[nets],th[2*nets],th[3*nets],arc[4]==-2,drive);
            v.delay+=wire[3]*v.slew;
            v.slew*=wire[2];
            return v;
        };
        int driver=slot[src];
        if(merge && driver>=0 && row[driver+1]-row[driver]>1) {
            const double identity=mode?INFINITY:-INFINITY;
            rcmodel::Result result{identity,identity};
            for(Index j=row[driver];j<row[driver+1];j++) {
                const auto& candidate=samples[2*j+mode];
                if(!isfinite(candidate.value.slew)) continue;
                auto v=load(candidate.value.slew,candidate.drive);
                result.delay=extreme(result.delay,v.delay,!mode);
                result.slew=extreme(result.slew,v.slew,!mode);
            }
            sample.value=result;
        } else {
            sample.value=load(slew,(mode?ew:lw)[src]);
        }
    }
}
template<int K>
__global__ void propagate(int count,int nx,int ny,int budget,int nets,const Index* nodes,const Index* row,
                          const Index* arcs,const double* wires,const double* xs,const double* ys,
                          const double* zs,const Index* sizes,const double* cap,const double* ext,
                          const double* shift,const double* coeff,double* late_at,double* early_at,
                          double* late_sl,double* early_sl,Index* late_tags,Index* early_tags,
                          const float* delay_bias,const float* slew_bias,double* late_extra,double* early_extra,rcmodel::Drive* late_wave,rcmodel::Drive* early_wave,const ArcSample* samples) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=2*count) return;
    bool late=k<count;
    if(!late) k-=count;
    Index* origins=late?late_tags:early_tags;
    Index launch=0;
    const int mode=late?0:1;
    const bool physical=(budget&2)!=0;
    const int tags=late&&(budget&1)?3:1;
    double* at=late?late_at:early_at;
    double* sl=late?late_sl:early_sl;
    const Index node=nodes[2*k], rf=node%2;
    const double identity=late?-INFINITY:INFINITY;
    double arrival[3]={identity,identity,identity}, slew=identity;
    double* extra=late?late_extra:early_extra;
    auto* waves=late?late_wave:early_wave;
    rcmodel::Drive winner{};
    double times[K];
    Index ids[K];
    if (K>1) {
        for (int j=0; j<K; ++j) {times[j]=identity; ids[j]=-1;}
    }
    const double* weights=coeff?coeff+(late?0:24):nullptr;
    for(Index e=row[k]; e<row[k+1]; ++e) {
        // Packed edge fields: src RF, net, delay table, slew table, clock launch, RF arc id.
        const Index* arc=arcs+6*e;
        const Index src=arc[0], net=arc[1], dt=arc[2];
        double delay,transition;
        rcmodel::Drive drive{};
        if(samples) {
            const auto& sample=samples[2*e+mode];
            if(!isfinite(sample.value.slew)) continue;
            delay=sample.value.delay;
            transition=sample.value.slew;
            if(dt>=0) drive=sample.drive;
        }else if(physical){
            if(!isfinite(at[tags*src]) && (tags==1 || (!isfinite(at[tags*src+1])&&!isfinite(at[tags*src+2]))))continue;
            const int lane=(2*mode+rf)*nets+net;
            const double* th=cap+(12+4*rf)*nets+net;
            rcmodel::Result value;
            if(dt>=0){
                auto gate=[&](double c){return rcmodel::Result{
                    lookup(dt,sl[src],c,xs,ys,zs,sizes,nx,ny,true),
                    lookup(arc[3],sl[src],c,xs,ys,zs,sizes,nx,ny)};
                };
                value=rcmodel::cell(gate,cap[lane],cap[4*nets+lane],cap[8*nets+lane],th[0],th[nets],th[2*nets],th[3*nets],drive);
            }else{
                value=rcmodel::wire(sl[src],wires[4*e+mode],th[0],th[nets],th[2*nets],th[3*nets],arc[4]==-2,waves[src]);
                value.delay+=wires[4*e+3]*value.slew;value.slew*=wires[4*e+2];
            }
            delay=value.delay;transition=value.slew;
        }else if(dt>=0){
            delay=lookup(dt,sl[src],cap[(2*mode+rf)*nets+net],xs,ys,zs,sizes,nx,ny);
            transition=lookup(arc[3],sl[src],cap[(2*mode+rf)*nets+net],xs,ys,zs,sizes,nx,ny);
        }else{
            delay=wires[2*e]+wires[2*e+1]*ext[net];
            transition=sqrt(sl[src]*sl[src]+4.84*delay*delay+1.e-20);
        }
        if(weights) {
            const double* line=weights+2*((dt>=0?2:0)+rf);
            delay=line[0]*delay+(line[1]+(delay_bias?delay_bias[2*arc[5]+mode]:0.));
            // A local cell-delay reference measures signed threshold-crossing times.
            if (!delay_bias || dt<0) delay=fmax(0.,delay);
        }
        if(shift) delay+=shift[arc[5]];
        bool reachable=false;
        for(int i=0;i<tags;++i) {
            double t=at[tags*src+i];
            if(isfinite(t)) {
                reachable=true;
                if(i==2 && arc[4] && arc[4]!=-2) t=0.;
                const double next=t+delay;
                if(K==1 && i==0 && (late?next>arrival[0]:next<arrival[0]))
                    launch=arc[4]<0?0:(arc[4]?arc[4]:origins[src]);
                arrival[i]=extreme(arrival[i],next,late);
            }
        }
        if (K>1 && isfinite(at[tags*src])) {
            const Index origin=arc[4]<0?0:(arc[4]?arc[4]:origins[K*src]);
            const bool first=!isfinite(times[0]);
            if (first) {times[0]=at[tags*src]+delay; ids[0]=origin;}
            else offer(times,ids,at[tags*src]+delay,origin,late);
            if (!arc[4]) {
                for (int j=1; j<K; ++j) {
                    const double other=extra[(K-1)*src+j-1];
                    if (!isfinite(other)) break;
                    const double next=other+delay;
                    if (first) {times[j]=next; ids[j]=origins[K*src+j];}
                    else {
                        if (late?next<times[K-1]:next>times[K-1]) break;
                        offer(times,ids,next,origins[K*src+j],late);
                    }
                }
            }
        }
        if(reachable && (late?transition>slew:transition<slew)){slew=transition;if(physical)winner=drive;}
    }
    if(weights && isfinite(slew)) {
        const double* line=weights+8+2*rf;
        slew=fmax(0.,line[0]*slew+(line[1]+(slew_bias?slew_bias[2*node+mode]:0.)));
    }
    if (K==1) origins[node]=launch;
    else {
        const double* line=weights?weights+12+2*nodes[2*k+1]:nullptr;
        for (int j=0; j<K; ++j) {
            origins[K*node+j]=isfinite(times[j])?ids[j]:0;
            if (j) extra[(K-1)*node+j-1]=line && isfinite(times[j])?line[0]*times[j]+line[1]:times[j];
        }
    }
    if(physical)waves[node]=winner;
    sl[node]=isfinite(slew)?slew:0.;
    for(int i=0;i<tags;++i) {
        double t=arrival[i];
        if(weights && isfinite(t)) {
            const double* line=weights+12+2*nodes[2*k+1];
            t=line[0]*t+line[1];
        }
        at[tags*node+i]=t;
    }
}
// Unbounded-by-template launch tags for exact small-design enumeration and
// larger K studies. Sorted finite entries precede one nonfinite sentinel.
__global__ void propagate_wide(int count,int width,int budget,const Index* nodes,const Index* row,
        const Index* arcs,const ArcSample* samples,const double* shift,double* la,double* ea,double* ls,double* es,
        Index* lt,Index* et,double* le,double* ee,rcmodel::Drive* lw,rcmodel::Drive* ew) {
    int thread=blockIdx.x*blockDim.x+threadIdx.x;
    if(thread>=2*count) return;
    bool late=thread<count;
    int k=late?thread:thread-count, mode=!late, cols=late&&(budget&1)?3:1;
    int v=nodes[2*k], used=0;
    double* at=late?la:ea; double* extra=late?le:ee; Index* tags=late?lt:et;
    double identity=late?-INFINITY:INFINITY, slew=identity, pi=identity, reg=identity;
    auto time=[&](int node,int rank)->double& {return rank?extra[size_t(node)*(width-1)+rank-1]:at[size_t(node)*cols];};
    rcmodel::Drive wave{};
    for(Index j=row[k];j<row[k+1];j++) {
        const auto& sample=samples[2*j+mode];
        if(!isfinite(sample.value.slew)) continue;
        const auto* a=arcs+6*j; int src=a[0];
        double delay=sample.value.delay+(shift?shift[a[5]]:0.);
        if(late?sample.value.slew>slew:sample.value.slew<slew) {
            slew=sample.value.slew;
            if(a[2]>=0) wave=sample.drive;
        }
        if(cols==3) {
            pi=fmax(pi,at[3*src+1]+delay);
            double from=at[3*src+2];
            if(isfinite(from)) reg=fmax(reg,(a[4] && a[4]!=-2?0.:from)+delay);
        }
        int limit=a[4]?1:width;
        for(int r=0;r<limit;r++) {
            double value=time(src,r)+delay;
            if(!isfinite(value)) break;
            Index label=a[4]<0?0:a[4]?a[4]:tags[size_t(src)*width+r], inserted=label;
            for(int b=0;b<=used && b<width;b++) {
                Index& id=tags[size_t(v)*width+b];double& t=time(v,b);
                if(b==used) {id=label;t=value;++used;break;}
                Index old=id;
                if((late?value>t:value<t) || (value==t && label<id)) {
                    double previous=t;t=value;value=previous;label=id;id=inserted;
                    // From this point the displaced pair continues down the list.
                    for(int q=b+1;old!=inserted && q<=used && q<width;q++) {
                        auto& next_id=tags[size_t(v)*width+q];auto& next=time(v,q);
                        if(q==used){next_id=label;next=value;++used;break;}
                        old=next_id;auto prior=next;next_id=label;next=value;label=old;value=prior;
                    }
                    break;
                }
                if(old==inserted) break;
            }
        }
    }
    if(used<width) time(v,used)=identity;
    if(!used) tags[size_t(v)*width]=0;
    if(cols==3){at[3*v+1]=pi;at[3*v+2]=reg;}
    (late?ls:es)[v]=isfinite(slew)?slew:0.;
    (late?lw:ew)[v]=wave;
}
extern "C" int dsta_forward_rc(int n,int nx,int ny,int budget,int nets,int candidates,const Index* nodes,const Index* row,
         const Index* arcs,const double* wire,const double* xs,const double* ys,const double* zs,
         const Index* sizes,const double* cap,const double* ext,const double* shift,const double* coeff,
         double* late_at,double* early_at,double* late_sl,double* early_sl,Index* late_tags,Index* early_tags,
         const float* delay_bias,const float* slew_bias,double* late_extra,double* early_extra,rcmodel::Drive* late_wave,rcmodel::Drive* early_wave,ArcSample* samples,int first,int count,
         const int* dst,const int* slot,const Index* full_row,bool merge,cudaStream_t stream) {
    if(samples) {
        electrical<<<(2*count+127)/128,128,0,stream>>>(first,count,nx,ny,budget,nets,dst,slot,full_row,arcs,wire,
                         xs,ys,zs,sizes,cap,late_at,early_at,late_sl,early_sl,samples,late_wave,early_wave,merge);
        auto status=cudaGetLastError();
        if(status!=cudaSuccess) return status;
    }
    auto run=[&](auto width) {
        propagate<decltype(width)::value><<<(2*n+127)/128,128,0,stream>>>(n,nx,ny,budget,nets,nodes,row,arcs,wire,xs,ys,zs,sizes,
                cap,ext,shift,coeff,late_at,early_at,late_sl,early_sl,late_tags,early_tags,delay_bias,slew_bias,late_extra,early_extra,late_wave,early_wave,samples);
    };
    switch (candidates) {
        case 1: run(std::integral_constant<int,1>{}); break;
        case 2: run(std::integral_constant<int,2>{}); break;
        case 4: run(std::integral_constant<int,4>{}); break;
        case 8: run(std::integral_constant<int,8>{}); break;
        default:
            if(candidates<1 || !samples) return cudaErrorInvalidValue;
            propagate_wide<<<(2*n+127)/128,128,0,stream>>>(n,candidates,budget,nodes,row,arcs,samples,shift,
                      late_at,early_at,late_sl,early_sl,late_tags,early_tags,late_extra,early_extra,late_wave,early_wave);
            break;
    }
    return cudaGetLastError();
}

extern "C" int dsta_forward(int n,int nx,int ny,int budget,int nets,int candidates,const Index* nodes,const Index* row,
         const Index* arcs,const double* wire,const double* xs,const double* ys,const double* zs,
         const Index* sizes,const double* cap,const double* ext,const double* shift,const double* coeff,
         double* late_at,double* early_at,double* late_sl,double* early_sl,Index* late_tags,Index* early_tags,
         const float* delay_bias,const float* slew_bias,double* late_extra,double* early_extra,cudaStream_t stream) {
    return dsta_forward_rc(n,nx,ny,budget,nets,candidates,nodes,row,arcs,wire,xs,ys,zs,sizes,cap,ext,shift,coeff,
                           late_at,early_at,late_sl,early_sl,late_tags,early_tags,delay_bias,slew_bias,late_extra,early_extra,nullptr,nullptr,nullptr,0,0,nullptr,nullptr,nullptr,false,stream);
}

// One endpoint timing check per thread. Keep its clock ancestry and corrected
// min/max in registers rather than materializing a checks x K x depth tensor.
__global__ void choose_launch(int n,int width,int depth,int data_cols,int capture_cols,bool late,
        const Index* pins,const Index* capture_ids,const Index* paths,const Index* origins,
        const double* at,const double* ck,const double* extra,double* result) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const Index pin=pins[i];
    const Index* capture=paths+capture_ids[i]*depth;
    double best=late?-INFINITY:INFINITY;
    for (int j=0; j<width; ++j) {
        const double time=j?extra[pin*(width-1)+j-1]:at[pin*data_cols];
        if (!isfinite(time)) break;
        const Index* launch=paths+origins[pin*width+j]*depth;
        Index common=-1;
        for (int k=0; k<depth && launch[k]>=0 && launch[k]==capture[k]; ++k) common=launch[k];
        const double credit=common<0?0.:fabs(at[common*data_cols]-ck[common*capture_cols]);
        best=extreme(best,late?time-credit:time+credit,late);
    }
    result[i]=best;
}
extern "C" int dsta_choose(int n,int width,int depth,int data_cols,int capture_cols,int late,
        const Index* pins,const Index* capture_ids,const Index* paths,const Index* origins,
        const double* at,const double* ck,const double* extra,double* result,cudaStream_t stream) {
    if (n) choose_launch<<<(n+127)/128,128,0,stream>>>(n,width,depth,data_cols,capture_cols,late,
        pins,capture_ids,paths,origins,at,ck,extra,result);
    return cudaGetLastError();
}

// Each thread builds one independent net in stable Prim visit order.
__global__ void net_rc(int nets,const Index* offsets,const Index* pins,const double* xy,const double* rc,
    double* cap,Index* ports,Index* tree,double* work,double* loads,double* edges) {
    const int net=blockIdx.x*blockDim.x+threadIdx.x;
    if(net>=nets) return;
    const Index begin=offsets[net], end=offsets[net+1], total=offsets[nets];
    Index* visit=tree, *parent=tree+total;
    double* best=work, *len=work+total, *delay=work+2*total, *res=work+3*total;
    const double r=rc[2*net],c=rc[2*net+1];
    for(Index k=begin;k<end;++k) {
        best[k]=fabs(xy[2*k]-xy[2*begin])+fabs(xy[2*k+1]-xy[2*begin+1]);
        parent[k]=begin;
    }
    best[begin]=-1.;
    delay[begin]=0.;
    res[begin]=0.;
    for(Index i=begin+1;i<end;++i) {
        Index k=begin;
        double d=INFINITY;
        for(Index j=begin+1;j<end;++j) {
            if(best[j]>=0 && best[j]<d) { k=j; d=best[j]; }
        }
        visit[i]=k;
        len[k]=d;
        best[k]=-1.;
        for(Index j=begin+1;j<end;++j) {
            double dist=fabs(xy[2*j]-xy[2*k])+fabs(xy[2*j+1]-xy[2*k+1]);
            if(dist<best[j]) {best[j]=dist; parent[j]=k;}
        }
    }
    for(Index i=end-1;i>begin;--i) {
        Index k=visit[i],p=parent[k];
        ports[p]+=ports[k];
        cap[p]+=cap[k]+c*len[k];
    }
    loads[net]=cap[begin];
    for(Index i=begin+1;i<end;++i) {
        Index k=visit[i],p=parent[k];
        delay[k]=delay[p]+r*len[k]*(cap[k]+.5*c*len[k]);
        res[k]=res[p]+r*len[k]*ports[k]/(ports[begin]>0?ports[begin]:1);
        for(int rf=0;rf<2;++rf) {
            double* out=edges+7*(2*(i-net-1)+rf);
            out[0]=2*pins[begin]+rf; out[1]=2*pins[k]+rf;
            out[2]=out[3]=-1.; out[4]=net; out[5]=delay[k]; out[6]=res[k];
        }
    }
}
extern "C" int dsta_rc(int n,const Index* offsets,const Index* pins,const double* xy,const double* rc,
       double* cap,Index* ports,Index* tree,double* work,double* loads,double* edges,cudaStream_t stream) {
    net_rc<<<(n+127)/128,128,0,stream>>>(n,offsets,pins,xy,rc,cap,ports,tree,work,loads,edges);
    return cudaGetLastError();
}
