#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include "rc_waveform.hpp"
#include "native_reverse.hpp"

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
template<int K,bool Record>
__device__ void offer(double (&times)[K], Index (&ids)[K], double t, Index id, bool late,int (&proofs)[K],int proof) {
    if (!isfinite(t)) return;
    const Index inserted=id;
    #pragma unroll
    for (int j=0; j<K; ++j) {
        const Index old_id=ids[j];
        const double old=times[j];
        if ((late?t>old:t<old) || (t==old && id<old_id)) {
            if(Record) {int previous=proofs[j];proofs[j]=proof;proof=previous;}
            times[j]=t; ids[j]=id;
            t=old; id=old_id;
        }
        if (old_id==inserted || old_id<0) break;
    }
}
__global__ void sample_values(size_t n,const ArcSample* samples,rcmodel::Result* values) {
    size_t e=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(e<n) values[e]=samples[e].value;
}
extern "C" int dsta_sample_values(size_t edges,const void* samples,rcmodel::Result* out) {
    if(edges) sample_values<<<(2*edges+255)/256,256>>>(2*edges,static_cast<const ArcSample*>(samples),out);
    return cudaGetLastError();
}
// Avoid constructing and transferring two full host candidate matrices.
__global__ void init_extra(size_t n, double* late, double* early) {
    size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < n) { late[i] = -INFINITY; early[i] = INFINITY; }
}
extern "C" int dsta_init_extra(size_t n, double* late, double* early) {
    if (n) init_extra<<<(n+255)/256,256>>>(n,late,early);
    return cudaGetLastError();
}

// Two RF pins per physical driver, each with a late and an early lane.
// A forced lane also refreshes its outgoing wires and any deferred latch arcs.
__global__ void mark_drivers(int n, const int* pins, unsigned char* changed) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) for (int j=0;j<4;++j) changed[4*pins[i]+j] = 1;
}
extern "C" int dsta_mark_drivers(int n, const int* pins, unsigned char* changed) {
    if (n) mark_drivers<<<(n+127)/128,128>>>(n,pins,changed);
    return cudaGetLastError();
}

__device__ void update_wave(int lane, unsigned char* changed, double before, double after,
                            const rcmodel::Drive& a, const rcmodel::Drive& b) {
    // Wire delay depends on the whole driver response, not only its slew.
    if (before != after || a.width != b.width || a.midpoint != b.midpoint ||
        a.start != b.start || a.upper != b.upper || a.poles.fast != b.poles.fast ||
        a.poles.slow != b.poles.slow || a.poles.slow_weight != b.poles.slow_weight)
        changed[lane] = 1;
}

__device__ __forceinline__ void electrical_step(int first, int count, int nx, int ny, int budget, int nets,
                           const int* dst, const Index* subset, const Index* arcs,
                           const double* wires, const double* xs, const double* ys, const double* zs,
                           const Index* sizes, const double* caps, const double* la, const double* ea,
                           const double* ls, const double* es, ArcSample* samples,
                           const rcmodel::Drive* lw, const rcmodel::Drive* ew, const unsigned char* changed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=2*count) return;
    int mode=i&1, e=subset ? subset[i/2] : first+i/2, rf=dst[e]&1;
    const Index* arc=arcs+6LL*e;
    int src=arc[0], net=arc[1], cols=(!mode && (budget&1))?3:1;
    // A change on a non-slew-winning input can still alter a wire delay.
    if(arc[2]<0 && arc[3]==-2) return; // nominal boundary in a packed batch
    bool multi=arc[2]<0 && arc[3]>0;
    if (!multi && changed && !changed[2*src+mode] && !changed[2*dst[e]+mode]) return;
    const double* at=(mode?ea:la)+cols*src;
    ArcSample& sample=samples[2LL*e+mode];
    const double source_slew=(mode?es:ls)[src];
    if((budget&4) ? !isfinite(source_slew) : (!isfinite(at[0]) && (cols==1 || (!isfinite(at[1]) && !isfinite(at[2]))))) {
        sample.value={0., NAN};
        return;
    }
    double slew=source_slew;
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
        if(!multi) {
            sample.value=load(slew,(mode?ew:lw)[src]);
            return;
        }
        // OpenSTA reduces both quantities independently over the driver's
        // input arcs. Equal values use the first arc in schedule order.
        rcmodel::WireEnvelope best;
        for(int j=arc[3]>>32;j<int(arc[3]);++j) {
            const auto& gate=samples[2LL*j+mode];
            if(!isfinite(gate.value.slew)) continue;
            best.offer(j,load(gate.value.slew,gate.drive),mode);
        }
        sample.value=best.delay<0?rcmodel::Result{0.,NAN}:best.value;
        sample.winners[0]=best.delay;
        sample.winners[1]=best.transition;
    }
}
__global__ void electrical(int first, int count, int nx, int ny, int budget, int nets,
                           const int* dst, const Index* subset, const Index* arcs,
                           const double* wires, const double* xs, const double* ys, const double* zs,
                           const Index* sizes, const double* caps, const double* la, const double* ea,
                           const double* ls, const double* es, ArcSample* samples,
                           const rcmodel::Drive* lw, const rcmodel::Drive* ew, const unsigned char* changed) {
    electrical_step(first,count,nx,ny,budget,nets,dst,subset,arcs,wires,xs,ys,zs,sizes,caps,la,ea,ls,es,samples,
            lw,ew,changed);
}
template<int K,bool Record>
__device__ __forceinline__ void propagate_step(int count,int nx,int ny,int budget,int nets,const Index* nodes,const Index* row,const int* subset,
                          const Index* arcs,const double* wires,const double* xs,const double* ys,
                          const double* zs,const Index* sizes,const double* cap,const double* ext,
                          const double* shift,const double* coeff,double* late_at,double* early_at,
                          double* late_sl,double* early_sl,Index* late_tags,Index* early_tags,
                          const float* delay_bias,const float* slew_bias,double* late_extra,double* early_extra,rcmodel::Drive* late_wave,rcmodel::Drive* early_wave,const ArcSample* samples,int* parent,int* pred,unsigned char* changed) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=2*count) return;
    bool late=k<count;
    if(!late) k-=count;
    if(subset) k=subset[k];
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
    int slew_edge=-1;
    double times[K];
    Index ids[K];int proofs[K],budget_proof[3]={-1,-1,-1};
    if(Record) for(int j=0;j<K;j++) proofs[j]=-1;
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
            if(dt>=0 && !(budget&8)) drive=sample.drive;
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
        if(arc[4]==INT64_MIN) {
            if((budget&4) && !(budget&8) && (late?transition>slew:transition<slew)) {
                slew=transition;slew_edge=e;winner=drive;
            }
            continue;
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
                if(Record && (late?next>arrival[i]:next<arrival[i])) budget_proof[i]=int(e)*(K+2)+(i?K-1+i:0);
                arrival[i]=extreme(arrival[i],next,late);
            }
        }
        if (K>1 && isfinite(at[tags*src])) {
            const Index origin=arc[4]<0?0:(arc[4]?arc[4]:origins[K*src]);
            const bool first=!isfinite(times[0]);
            if (first) {times[0]=at[tags*src]+delay; ids[0]=origin;if(Record) proofs[0]=int(e)*(K+2);}
            else offer<K,Record>(times,ids,at[tags*src]+delay,origin,late,proofs,int(e)*(K+2));
            if (!arc[4]) {
                for (int j=1; j<K; ++j) {
                    const double other=extra[(K-1)*src+j-1];
                    if (!isfinite(other)) break;
                    const double next=other+delay;
                    if (first) {times[j]=next; ids[j]=origins[K*src+j];if(Record) proofs[j]=int(e)*(K+2)+j;}
                    else {
                        if (late?next<times[K-1]:next>times[K-1]) break;
                        offer<K,Record>(times,ids,next,origins[K*src+j],late,proofs,int(e)*(K+2)+j);
                    }
                }
            }
        }
        if(!(budget&8) && (reachable || (budget&4)) && (late?transition>slew:transition<slew)){slew=transition;slew_edge=e;if(physical)winner=drive;}
    }
    if(weights && isfinite(slew)) {
        const double* line=weights+8+2*rf;
        slew=fmax(0.,line[0]*slew+(line[1]+(slew_bias?slew_bias[2*node+mode]:0.)));
    }
    if(Record) {
        int* out=pred+(size_t(node)*2+mode)*(K+2);
        for(int j=0;j<K;j++) out[j]=K==1?budget_proof[0]:proofs[j];
        out[K]=budget_proof[1];out[K+1]=budget_proof[2];
    }
    if (K==1) origins[node]=launch;
    else {
        const double* line=weights?weights+12+2*nodes[2*k+1]:nullptr;
        for (int j=0; j<K; ++j) {
            origins[K*node+j]=isfinite(times[j])?ids[j]:0;
            if (j) extra[(K-1)*node+j-1]=line && isfinite(times[j])?line[0]*times[j]+line[1]:times[j];
        }
    }
    if(changed && !(budget&8)) update_wave(2*node+mode,changed,sl[node],slew,waves[node],winner);
    if(physical && !(budget&8))waves[node]=winner;
    if(parent && !(budget&8)) parent[2*node+mode]=slew_edge;
    if(!(budget&8)) sl[node]=isfinite(slew)?slew:((budget&4)?NAN:0.);
    for(int i=0;i<tags;++i) {
        double t=arrival[i];
        if(weights && isfinite(t)) {
            const double* line=weights+12+2*nodes[2*k+1];
            t=line[0]*t+line[1];
        }
        at[tags*node+i]=t;
    }
}
template<int K,bool Record>
__global__ void propagate(int count,int nx,int ny,int budget,int nets,const Index* nodes,const Index* row,const int* subset,
                          const Index* arcs,const double* wires,const double* xs,const double* ys,
                          const double* zs,const Index* sizes,const double* cap,const double* ext,
                          const double* shift,const double* coeff,double* late_at,double* early_at,
                          double* late_sl,double* early_sl,Index* late_tags,Index* early_tags,
                          const float* delay_bias,const float* slew_bias,double* late_extra,double* early_extra,rcmodel::Drive* late_wave,rcmodel::Drive* early_wave,const ArcSample* samples,int* parent,int* pred,unsigned char* changed) {
    propagate_step<K,Record>(count,nx,ny,budget,nets,nodes,row,subset,arcs,wires,xs,ys,zs,sizes,cap,ext,shift,coeff,late_at,
            early_at,late_sl,early_sl,late_tags,early_tags,delay_bias,slew_bias,late_extra,
            early_extra,late_wave,early_wave,samples,parent,pred,changed);
}
// Unbounded-by-template launch tags for exact small-design enumeration and
// larger K studies. Sorted finite entries precede one nonfinite sentinel.
__global__ void propagate_wide(int count,int width,int budget,const Index* nodes,const Index* row,const int* subset,
        const Index* arcs,const ArcSample* samples,const double* shift,double* la,double* ea,double* ls,double* es,
        Index* lt,Index* et,double* le,double* ee,rcmodel::Drive* lw,rcmodel::Drive* ew,int* parent,unsigned char* changed) {
    int thread=blockIdx.x*blockDim.x+threadIdx.x;
    if(thread>=2*count) return;
    bool late=thread<count;
    int k=late?thread:thread-count, mode=!late, cols=late&&(budget&1)?3:1;
    if(subset) k=subset[k];
    int v=nodes[2*k], used=0;
    double* at=late?la:ea; double* extra=late?le:ee; Index* tags=late?lt:et;
    double identity=late?-INFINITY:INFINITY, slew=identity, pi=identity, reg=identity;
    auto time=[&](int node,int rank)->double& {return rank?extra[size_t(node)*(width-1)+rank-1]:at[size_t(node)*cols];};
    rcmodel::Drive wave{};
    int slew_edge=-1;
    for(Index j=row[k];j<row[k+1];j++) {
        const auto& sample=samples[2*j+mode];
        if(!isfinite(sample.value.slew)) continue;
        const auto* a=arcs+6*j; int src=a[0];
        double delay=sample.value.delay+(shift?shift[a[5]]:0.);
        if(!(budget&8) && (late?sample.value.slew>slew:sample.value.slew<slew)) {
            slew=sample.value.slew;slew_edge=j;
            if(a[2]>=0) wave=sample.drive;
        }
        if(a[4]==INT64_MIN) continue;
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
    if(changed && !(budget&8)) update_wave(2*v+mode,changed,(late?ls:es)[v],slew,(late?lw:ew)[v],wave);
    if(!(budget&8)) (late?ls:es)[v]=isfinite(slew)?slew:((budget&4)?NAN:0.);
    if(!(budget&8)) (late?lw:ew)[v]=wave;
    if(parent && !(budget&8)) parent[2*v+mode]=slew_edge;
}
extern "C" int dsta_forward_rc(int n,int nx,int ny,int budget,int nets,int candidates,const Index* nodes,const Index* row,
         const Index* arcs,const double* wire,const double* xs,const double* ys,const double* zs,
         const Index* sizes,const double* cap,const double* ext,const double* shift,const double* coeff,
         double* late_at,double* early_at,double* late_sl,double* early_sl,Index* late_tags,Index* early_tags,
         const float* delay_bias,const float* slew_bias,double* late_extra,double* early_extra,rcmodel::Drive* late_wave,rcmodel::Drive* early_wave,ArcSample* samples,int first,int count,
         const int* dst,const int* dirty_slots,const Index* dirty_edges,bool sparse,int* parent,int* pred,unsigned char* changed,cudaStream_t stream) {
    if(samples && !(budget&8)) {
        electrical<<<(2*count+127)/128,128,0,stream>>>(first,count,nx,ny,budget,nets,dst,sparse?dirty_edges:nullptr,arcs,wire,
                         xs,ys,zs,sizes,cap,late_at,early_at,late_sl,early_sl,samples,late_wave,early_wave,changed);
        auto status=cudaGetLastError();
        if(status!=cudaSuccess) return status;
    }
    auto dispatch=[&](auto width,auto record) {
        propagate<decltype(width)::value,decltype(record)::value><<<(2*n+127)/128,128,0,stream>>>(n,nx,ny,budget,nets,nodes,row,sparse?dirty_slots:nullptr,arcs,wire,xs,ys,zs,sizes,
                cap,ext,shift,coeff,late_at,early_at,late_sl,early_sl,late_tags,early_tags,delay_bias,slew_bias,late_extra,early_extra,late_wave,early_wave,samples,parent,pred,changed);
    };
    auto run=[&](auto width){if(pred) dispatch(width,std::true_type{});else dispatch(width,std::false_type{});};
    switch (candidates) {
        case 1: run(std::integral_constant<int,1>{}); break;
        case 2: run(std::integral_constant<int,2>{}); break;
        case 4: run(std::integral_constant<int,4>{}); break;
        case 8: run(std::integral_constant<int,8>{}); break;
        case 16: run(std::integral_constant<int,16>{}); break;
        default:
            if(candidates<1 || !samples) return cudaErrorInvalidValue;
            propagate_wide<<<(2*n+127)/128,128,0,stream>>>(n,candidates,budget,nodes,row,sparse?dirty_slots:nullptr,arcs,samples,shift,
                      late_at,early_at,late_sl,early_sl,late_tags,early_tags,late_extra,early_extra,late_wave,early_wave,parent,changed);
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
                           late_at,early_at,late_sl,early_sl,late_tags,early_tags,delay_bias,slew_bias,late_extra,early_extra,nullptr,nullptr,nullptr,0,0,nullptr,nullptr,nullptr,false,nullptr,nullptr,nullptr,stream);
}

// One endpoint timing check per thread. Keep its clock ancestry and corrected
// min/max in registers rather than materializing a checks x K x depth tensor.
__device__ double choose_one(int width,int depth,int data_cols,int capture_cols,bool late,
        Index pin,Index cid,const Index* paths,const Index* origins,const double* at,const double* ck,
        const double* extra,int2& selected,int& credit_sign,int opp_depth,const Index* opp_paths,
        const double* src_span,const double* tgt_span,const double* clock_at) {
    const bool cross=cid<0;
    const Index offset=cross?(-cid-1)*opp_depth:cid*depth;
    const Index* capture=(cross?opp_paths:paths)+offset;
    double best=late?-INFINITY:INFINITY;
    selected=make_int2(0,-1);
    for (int j=0; j<width; ++j) {
        const double time=j?extra[pin*(width-1)+j-1]:at[pin*data_cols];
        if (!isfinite(time)) break;
        // Launches are sorted. Nonnegative CRPR credit can only make the
        // remaining candidates less critical, with ties won by the first rank.
        if (late ? time<=best : time>=best) break;
        const Index* launch=paths+origins[pin*width+j]*depth;
        Index common=-1;
        double credit=0.;int sign=0;
        if(cross) {
            int k=0;
            for(; k<min(depth,opp_depth) && launch[k]>=0 && capture[k]>=0
                    && (launch[k]/2)==(capture[k]/2); ++k) {}
            if(k) {
                double a=src_span[(launch-paths)+k-1], b=tgt_span[offset+k-1];
                double signed_span=fabs(a)<=fabs(b)?a:b;
                sign=((signed_span>0.)-(signed_span<0.))*(late?1:-1);
                credit=fabs(signed_span);
                // Negative encoding distinguishes an opposite-phase derivative from no common pin.
                common=fabs(a)<=fabs(b)?launch[k-1]:-2-capture[k-1];
            }
        } else {
            for (int k=0; k<depth && launch[k]>=0 && launch[k]==capture[k]; ++k) common=launch[k];
            if(common>=0) credit=fabs((clock_at?clock_at:at)[common*data_cols]-ck[common*capture_cols]);
        }
        double candidate=late?time-credit:time+credit;
        if(late?candidate>best:candidate<best) { best=candidate; selected=make_int2(j,common);credit_sign=sign; }
    }
    return best;
}
__global__ void choose_launch(int n,int width,int depth,int data_cols,int capture_cols,bool late,
        const Index* pins,const Index* capture_ids,const Index* paths,const Index* origins,
        const double* at,const double* ck,const double* extra,double* result,int2* winner,
        int opp_depth=0,const Index* opp_paths=nullptr,const double* src_span=nullptr,const double* tgt_span=nullptr,
        const double* clock_at=nullptr) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const Index pin=pins[i];
    const Index cid=capture_ids[i];
    int2 selected;int sign=0;
    result[i]=choose_one(width,depth,data_cols,capture_cols,late,pin,cid,paths,origins,at,ck,extra,
                          selected,sign,opp_depth,opp_paths,src_span,tgt_span,clock_at);
    if(winner) winner[i]=selected;
}
extern "C" int dsta_choose(int n,int width,int depth,int data_cols,int capture_cols,int late,
        const Index* pins,const Index* capture_ids,const Index* paths,const Index* origins,
        const double* at,const double* ck,const double* extra,double* result,cudaStream_t stream) {
    if (n) choose_launch<<<(n+127)/128,128,0,stream>>>(n,width,depth,data_cols,capture_cols,late,
        pins,capture_ids,paths,origins,at,ck,extra,result,nullptr);
    return cudaGetLastError();
}

extern "C" int dsta_choose_record(int n,int width,int depth,int data_cols,int capture_cols,int late,
        const Index* pins,const Index* capture_ids,const Index* paths,const Index* origins,
        const double* at,const double* ck,const double* extra,double* result,int2* winner) {
    if(n) choose_launch<<<(n+127)/128,128>>>(n,width,depth,data_cols,capture_cols,late,pins,capture_ids,
        paths,origins,at,ck,extra,result,winner);
    return cudaGetLastError();
}

extern "C" int dsta_choose_phases(int n,int width,int depth,int data_cols,int capture_cols,int late,
        const Index* pins,const Index* capture_ids,const Index* paths,const Index* origins,
        const double* at,const double* ck,const double* extra,double* result,int2* winner,
        int opposite_depth,const Index* opp_paths,const double* src_span,const double* tgt_span) {
    if(n) choose_launch<<<(n+127)/128,128>>>(n,width,depth,data_cols,capture_cols,late,pins,capture_ids,
        paths,origins,at,ck,extra,result,winner,opposite_depth,opp_paths,src_span,tgt_span);
    return cudaGetLastError();
}

__global__ void gather_checks(int n,int cols,const int* ids,const double* la,const double* ea,
                              const double* ls,const double* es,double* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int v=ids[i]; double* p=out+size_t(i)*(cols+3);
    for(int j=0;j<cols;j++) p[j]=la[size_t(v)*cols+j];
    p[cols]=ea[v];p[cols+1]=ls[v];p[cols+2]=es[v];
}
extern "C" int dsta_gather_checks(int n,int cols,const int* ids,const double* la,const double* ea,
                                  const double* ls,const double* es,double* out) {
    if(n) gather_checks<<<(n+127)/128,128>>>(n,cols,ids,la,ea,ls,es,out);
    return cudaGetLastError();
}

// Sparse downloads are used only by the host pullback/diagnostics. Tags fit
// exactly in FP64 because the graph indexes (and launch ids) are 32 bit.
__global__ void gather_state(int count,int cols,int width,const int* slots,const Index* nodes,
                             const double* la,const double* ea,const double* ls,const double* es,
                             const Index* lt,const Index* et,const double* le,const double* ee,
                             const int* parent,double* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count) return;
    int v=nodes[2*slots[i]];
    double* p=out+size_t(i)*(cols+3+4*width);
    for(int j=0;j<cols;j++) *p++=la[size_t(v)*cols+j];
    *p++=ea[v];*p++=ls[v];*p++=es[v];
    for(int h=0;h<2;h++) {
        *p++=parent[2*v+h];
        for(int j=0;j<width;j++) *p++=(h?et:lt)[size_t(v)*width+j];
        for(int j=1;j<width;j++) *p++=(h?ee:le)[size_t(v)*(width-1)+j-1];
    }
}
extern "C" int dsta_gather_state(int n,int cols,int width,const int* slots,const Index* nodes,
                                 const double* la,const double* ea,const double* ls,const double* es,
                                 const Index* lt,const Index* et,const double* le,const double* ee,
                                 const int* parent,double* out) {
    if(n) gather_state<<<(n+127)/128,128>>>(n,cols,width,slots,nodes,la,ea,ls,es,lt,et,le,ee,parent,out);
    return cudaGetLastError();
}
__global__ void gather_samples(int count,const Index* ids,const ArcSample* samples,rcmodel::Result* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count*2) out[i]=samples[2*ids[i/2]+i%2].value;
}
extern "C" int dsta_gather_samples(int n,const Index* ids,const void* samples,rcmodel::Result* out) {
    if(n) gather_samples<<<(2*n+127)/128,128>>>(n,ids,static_cast<const ArcSample*>(samples),out);
    return cudaGetLastError();
}

__global__ void reverse_seed(int n,const ReverseSeed* seeds,int lanes,double* adj,double* slew_adj) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    auto s=seeds[i];
    if(s.rank==-3) atomicAdd(slew_adj+s.pin,s.weight);
    else atomicAdd(adj+size_t(s.pin)*lanes+(s.rank>=0?s.rank:lanes-3-s.rank),s.weight);
}
extern "C" int dsta_seed(int n,const ReverseSeed* seeds,int lanes,double* adj,double* slew_adj) {
    if(n) reverse_seed<<<(n+127)/128,128>>>(n,seeds,lanes,adj,slew_adj);
    return cudaGetLastError();
}

__device__ double retained(const ReverseView& v,int node,int r) {
    return r<=0 ? v.at[size_t(node)*v.cols-r] : v.extra[size_t(node)*(v.width-1)+r-1];
}
__device__ int waveform_gate(const ReverseView& v,int edge,bool slew) {
    const Index* a=v.edges+6LL*edge;
    if(a[2]>=0) return edge;
    if(a[3]>0) return static_cast<const ArcSample*>(v.samples)[2LL*edge+v.mode].winners[slew];
    return v.slew_parent[2*a[0]+v.mode];
}
// Differentiate the same finite solver, inequalities and fallbacks used in forward.
template<bool cooperative=false>
__device__ LocalPartial reverse_partial(const ReverseView& v,int edge,int dest,int gate) {
    const Index* a=v.edges+6LL*edge;
    if(gate<0) return {0.,0.,0.,0.,0.,0.,-1};
    const Index* driver=v.edges+6LL*gate;
    int src=driver[0],rf=(a[2]>=0?dest:a[0])&1,net=driver[1],n=v.nets;
    int lane=(2*v.mode+rf)*n+net;
    double base=v.caps[lane],far=v.caps[4*n+lane],tr=v.slew[src];
    const double* th=v.caps+(12+4*rf)*n+net;
    auto evaluate=[&](double x,double c) {
        auto lut=[&](double y){return rcmodel::Result{
            lookup(driver[2],x,y,v.xs,v.ys,v.zs,v.sizes,v.nx,v.ny,true),
            lookup(driver[3],x,y,v.xs,v.ys,v.zs,v.sizes,v.nx,v.ny)};};
        rcmodel::Drive wave{};
        auto value=rcmodel::cell(lut,base+c,far,v.caps[8*n+lane],th[0],th[n],th[2*n],th[3*n],wave);
        if(gate!=edge) {
            const double* wire=v.wire+4LL*edge;
            value=rcmodel::wire(value.slew,wire[v.mode],th[0],th[n],th[2*n],th[3*n],false,wave);
            value.delay+=wire[3]*value.slew;value.slew*=wire[2];
        }
        return value;
    };
    // In sparse mode four lanes share one unique RF arc. Only the
    // leader claims and publishes its Jacobian cache entry.
    int sub=cooperative?threadIdx.x%4:0;
    unsigned mask=15u<<(threadIdx.x&28);
    LocalPartial* cached=nullptr;
    if(v.partial) {
        int slot=0;
        if(sub==0) {
            int& idx=v.partial_slots[2LL*edge+v.mode];
            if(idx==0) {int next=atomicAdd(v.partial_used,1);idx=next<v.partial_capacity?next+1:-1;}
            slot=idx;
        }
        if(cooperative) slot=__shfl_sync(mask,slot,0,4);
        if(slot>0) cached=v.partial+slot-1;
    }
    if(cached && cached->gate==gate && cached->slew==tr && cached->cap==base) return *cached;
    auto nominal=static_cast<const ArcSample*>(v.samples)[2LL*edge+v.mode].value;
    // For split winners the nominal pair must belong to the same wave
    // as both perturbations, or the kink detection would reject the step.
    if(a[2]<0 && a[3]>0 && waveform_gate(v,edge,false)!=waveform_gate(v,edge,true))
        nominal=evaluate(tr,0.);
    rcmodel::Result dx{},dy{};
    if(cooperative) {
        // Each pair solves positive and negative perturbations together.
        // local_partial still chooses the step, retries and one-sided fallback.
        bool load=sub>=2;
        double room=load?base-far:tr;
        double step=1.e-6*fmax(1.,load?base:fabs(tr));
        unsigned pair=3u<<(threadIdx.x&30);
        rcmodel::Result lower{};
        auto derivative=rcmodel::local_partial([&](double x) {
            if(x<0.) return lower;
            double delta=(sub&1)?-fmin(x,fmax(room,0.)):x;
            auto y=evaluate(load?tr:tr+delta,load?delta:0.);
            lower={__shfl_sync(pair,y.delay,1,2),__shfl_sync(pair,y.slew,1,2)};
            return rcmodel::Result{__shfl_sync(pair,y.delay,0,2),__shfl_sync(pair,y.slew,0,2)};
        },nominal,step,room);
        dx={__shfl_sync(mask,derivative.delay,0,4),__shfl_sync(mask,derivative.slew,0,4)};
        dy={__shfl_sync(mask,derivative.delay,2,4),__shfl_sync(mask,derivative.slew,2,4)};
    } else {
        dx=rcmodel::local_partial([&](double x){return evaluate(tr+x,0.);},nominal,1.e-6*fmax(1.,fabs(tr)),tr);
        dy=rcmodel::local_partial([&](double y){return evaluate(tr,y);},nominal,1.e-6*fmax(1.,base),base-far);
    }
    LocalPartial out{tr,base,dx.delay,dx.slew,dy.delay,dy.slew,gate};
    if(cached && sub==0) *cached=out;
    return out;
}
__device__ void reverse_local(const ReverseView& v,int edge,int dest,double wd,double ws,
                              double* slew_adj,double* loads) {
    auto p=reverse_partial(v,edge,dest,waveform_gate(v,edge,ws!=0.));
    if(p.gate<0) return;
    auto* driver=v.edges+6LL*p.gate;
    atomicAdd(slew_adj+driver[0],wd*p.dx_delay+ws*p.dx_slew);
    atomicAdd(loads+driver[1],wd*p.dy_delay+ws*p.dy_slew);
}
__device__ int reverse_winner(const ReverseView& v,int slot,int node,int lane,int& parent) {
    const auto* samples=static_cast<const ArcSample*>(v.samples);
    int lanes=v.width+2,rank=lane<v.width?lane:v.width-1-lane,win=-1;
    Index tag=rank<0?0:v.tags[size_t(node)*v.width+rank];
    double best=v.mode?INFINITY:-INFINITY;
    if(v.pred) {
        int proof=v.pred[(size_t(node)*2+v.mode)*lanes+lane];
        if(proof>=0) {win=proof/lanes;int p=proof%lanes;parent=p<v.width?p:v.width-1-p;}
    } else for(Index j=v.row[slot];j<v.row[slot+1];j++) {
        auto value=samples[2*j+v.mode].value;
        if(!isfinite(value.slew)) continue;
        const Index* a=v.edges+j*6;
        if(a[4]==INT64_MIN) continue;
        int src=a[0],width=(rank<0 || a[4])?1:v.width;
        double delay=value.delay+(v.shift?v.shift[a[5]]:0.);
        for(int k=0;k<width;k++) {
            int r=rank<0?rank:k;
            double time=retained(v,src,r);if(!isfinite(time)) break;
            Index label=a[4]<0?0:a[4]?a[4]:v.tags[size_t(src)*v.width+k];
            if(rank>=0 && label!=tag) continue;
            double x=(r==-2 && a[4] && a[4]!=-2?0.:time)+delay;
            if(v.mode?x<best:x>best){best=x;win=j;parent=r;}
        }
    }
    return win;
}
__global__ void reverse_level(ReverseView v,int first,int count,int stage,double* adj,double* slew_adj,
                              double* loads,double* delays) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    const int* slots=stage==2?v.electric_slots:v.timing_slots;
    int slot=slots?slots[first+i]:first+i,node=v.nodes[2*slot],lanes=v.width+2;
    auto* weights=adj+size_t(node)*lanes;
    int st=v.slew_parent[2*node+v.mode];double sw=slew_adj[node];
    // Clock-only arrivals have different winners from the data tags. They
    // share the physical slew state, and thus the local DMP derivatives.
    if(stage!=2 && v.clock_adj[0]) for(int side=0;side<2;++side) {
        double w=v.clock_adj[side][node];
        if(!w) continue;
        int j=v.clock_parent[side][2*node+v.mode];
        if(j<0) continue;
        const auto* a=v.edges+6LL*j;
        atomicAdd(delays+a[5],w);
        atomicAdd(v.clock_adj[side]+a[0],w);
        reverse_local(v,j,node,w,0.,slew_adj,loads);
    }
    for(int lane=0;stage!=2 && lane<v.width+v.cols-1;lane++) {
        double w=weights[lane];if(w==0.) continue;
        int rank=lane<v.width?lane:v.width-1-lane, parent=0;
        int win=reverse_winner(v,slot,node,lane,parent);
        if(win<0) continue;
        const auto* a=v.edges+6LL*win;
        atomicAdd(delays+a[5],w);
        if(rank!=-2 || !a[4] || a[4]==-2)
            atomicAdd(adj+size_t(a[0])*lanes+(parent>=0?parent:v.width-1-parent),w);
        reverse_local(v,win,node,w,0.,slew_adj,loads);
    }
    if(stage!=1 && sw && st>=0) reverse_local(v,st,node,0.,sw,slew_adj,loads);
}
extern "C" int dsta_reverse_level(ReverseView v,int first,int count,int stage,double* adj,double* slew_adj,
                                  double* loads,double* delays) {
    if(count) reverse_level<<<(count+127)/128,128>>>(v,first,count,stage,adj,slew_adj,loads,delays);
    return cudaGetLastError();
}

__global__ void clock_links(int n,const ClockLink* links,int* parents) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) for(int h=0;h<2;++h) parents[2*links[i].pin+h]=links[i].parent[h];
}
extern "C" int dsta_clock_links(int n,const ClockLink* links,int* parents) {
    if(n) clock_links<<<(n+127)/128,128>>>(n,links,parents);
    return cudaGetLastError();
}

__device__ double constraint_seed(ObjectiveSeed s,const ReverseView& data,const ReverseView& capture,bool other) {
    int t=s.table;
    double x=data.slew[s.pin],y=capture.slew[s.clock];
    const double* grid=other?data.ys+t*data.ny:data.xs+t*data.nx;
    int a=0;
    while(a<data.sizes[2*t+int(other)] && (other?y:x)>=grid[a+1]) ++a;
    auto value=[&](double z){return lookup(t,other?x:z,other?z:y,data.xs,data.ys,data.zs,
                                            data.sizes,data.nx,data.ny,true);};
    double w=(value(grid[a])-value(grid[a+1]))/(grid[a+1]-grid[a]);
    return w;
}
// One pass seeds the data lane, the other seeds capture and CRPR. No
// per-pin tape, NLDM operand or retained predecessor leaves the device.
__global__ void objective_seed(int n,const ObjectiveSeed* seeds,ReverseView data,ReverseView capture,
                               bool other,double* adj,double* slew_adj) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    auto s=seeds[i];
    int lanes=data.width+2;
    if(!other) atomicAdd(adj+size_t(s.pin)*lanes+(s.rank>=0?s.rank:data.width-1-s.rank),s.weight);
    else if(s.clock>=0 && s.rank>=0) atomicAdd(capture.clock_adj[s.side]+s.clock,-s.weight);
    if(s.table>=0) atomicAdd(slew_adj+(other?s.clock:s.pin),constraint_seed(s,data,capture,other));
    if(s.common>=0) {
        if(s.cross>=0) {
            auto* clock=other?capture.clock_adj[s.cross]:data.clock_adj[s.cross];
            atomicAdd(clock+s.common,other?-s.credit:s.credit);
        } else {
            double diff=retained(data,s.common,0)-retained(capture,s.common,0);
            double w=(diff>0.)-(diff<0.);
            atomicAdd(adj+size_t(s.common)*lanes,other?-w:w);
        }
    }
}
extern "C" int dsta_objective_seed(int n,const ObjectiveSeed* seeds,ReverseView data,ReverseView capture,
                                    bool other,double* adj,double* slew_adj) {
    if(n) objective_seed<<<(n+127)/128,128>>>(n,seeds,data,capture,other,adj,slew_adj);
    return cudaGetLastError();
}
__global__ void gradient_rows(int n,const double* a,const double* b,int capacity,int* count,GradientRow* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n || (!a[i] && !b[i])) return;
    int k=atomicAdd(count,1);
    if(k<capacity) out[k]={i,a[i],b[i]};
}
extern "C" int dsta_gradient_rows(int n,const double* a,const double* b,int capacity,int* count,GradientRow* out) {
    if(n) gradient_rows<<<(n+255)/256,256>>>(n,a,b,capacity,count,out);
    return cudaGetLastError();
}

// Seed unchanged DMP samples before applying the same waveform-based
// invalidation as a scalar edit. The graph-slew samples span all phases.
__global__ void batch_samples(int n,const int* packed,const ArcSample* src,ArcSample* dst) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<2*n) dst[i]=src[2*packed[i/2]+i%2];
}
extern "C" int dsta_batch_samples(int n,const int* packed,const void* src,void* dst) {
    if(n) batch_samples<<<(2*n+127)/128,128>>>(n,packed,static_cast<const ArcSample*>(src),
                                                 static_cast<ArcSample*>(dst));
    return cudaGetLastError();
}
__global__ void batch_gather(int n,int width,int cols,const int* pins,BatchState dst,BatchState src) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int v=2*pins[i/2]+i%2;
    for(int j=0;j<cols;j++) dst.at[i*cols+j]=src.at[v*cols+j];
    dst.early[i]=src.early[v];
    for(int j=0;j<width;j++) {
        dst.tags[size_t(i)*width+j]=src.tags[size_t(v)*width+j];
        dst.early_tags[size_t(i)*width+j]=src.early_tags[size_t(v)*width+j];
    }
    for(int j=0;j<width-1;j++) {
        dst.extra[size_t(i)*(width-1)+j]=src.extra[size_t(v)*(width-1)+j];
        dst.early_extra[size_t(i)*(width-1)+j]=src.early_extra[size_t(v)*(width-1)+j];
    }
    if(!src.wave) return;
    dst.slew[i]=src.slew[v];dst.early_slew[i]=src.early_slew[v];
    using Wave=rcmodel::Drive;
    static_cast<Wave*>(dst.wave)[i]=static_cast<Wave*>(src.wave)[v];
    static_cast<Wave*>(dst.early_wave)[i]=static_cast<Wave*>(src.early_wave)[v];
}
extern "C" int dsta_batch_gather(int n,int width,int cols,const int* pins,BatchState dst,BatchState src) {
    if(n) batch_gather<<<(n+127)/128,128>>>(n,width,cols,pins,dst,src);
    return cudaGetLastError();
}
extern "C" int dsta_batch_choose(int n,int width,int depth,int data_cols,int capture_cols,int late,
        const Index* pins,const Index* capture_ids,const Index* paths,const Index* origins,
        const double* at,const double* ck,const double* extra,double* result,
        int opposite_depth,const Index* opp_paths,const double* src_span,const double* tgt_span,const double* clock_at) {
    if(n) choose_launch<<<(n+127)/128,128>>>(n,width,depth,data_cols,capture_cols,late,pins,capture_ids,
        paths,origins,at,ck,extra,result,nullptr,opposite_depth,opp_paths,src_span,tgt_span,clock_at);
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

__global__ void update_values(int n,const DeviceUpdate* updates,double* values) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n) values[updates[i].index]=updates[i].value;
}
extern "C" int dsta_update_values(int n,const DeviceUpdate* updates,double* values) {
    if(n) update_values<<<(n+127)/128,128>>>(n,updates,values);return cudaGetLastError();
}

// One owner per endpoint RF. Traverse checks in Liberty order and keep
// the first minimum, including ties across phases. Only negative slack
// contributes to TNS, so a nonnegative latch opening never needs a seed.
__global__ void choose_endpoint(int n,int h,const int* head,const EndpointOp* ops,CheckBank b,
                                PickView v,double* slack,Pick* picks) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int slot=h*n+i;
    double best=slack[slot];
    Pick pick{};
    int original=v.refs?2*v.refs[i/2].index+i%2:i;
    for(int j=head[original];j>=0;j=ops[j].next) {
        auto op=ops[j];
        if(v.refs) op.pin=2*v.refs[i/2].pin+i%2;
        const double* at=v.at+size_t(op.pin)*(h?1:b.cols);
        ObjectiveSeed seed{op.pin,0};
        seed.weight=h?1.:-1.;
        double value;
        if(op.clock>=0) {
            int2 won;int sign=0;
            double arr=choose_one(v.width,v.depth,h?1:b.cols,h?b.cols:1,!h,op.pin,op.capture_id,
                  v.path,v.tags,v.at,v.clock_other,v.extra,won,sign,v.opp_depth,v.opposite,
                  v.source_span,v.target_span,v.clock_at);
            seed.clock=op.clock;seed.side=op.side;seed.table=op.table;seed.rank=won.x;
            double m=op.table<0?op.margin:lookup(op.table,v.slew[op.pin],op.slew,b.xs,b.ys,b.zs,b.sizes,b.nx,b.ny,true);
            double x=h?arr-op.capture+op.span-b.unc:op.capture+op.span-arr-b.unc;
            if(!h && b.cols==3 && b.in_budget-at[1]<x) {
                x=b.in_budget-at[1];seed.rank=-1;
            } else {
                seed.common=won.y;
                if(seed.common!=-1 && op.side) {
                    seed.cross=seed.common<0;
                    if(seed.cross) seed.common=-2-seed.common;
                    seed.credit=sign;
                }
            }
            value=x-m;
            if(isfinite(op.open)) value=fmin(value,fmax(0.,op.open+op.span-op.window-arr-b.unc));
        } else if(b.cols==3) {
            if(h) continue;
            bool reg=b.out_reg-at[2]<=b.out_pi-at[1];
            value=reg?b.out_reg-at[2]:b.out_pi-at[1];
            seed.rank=reg?-2:-1;
        } else value=h?at[0]-op.capture+op.span-b.unc:op.capture-at[0]-b.unc;
        if(isfinite(value) && value<best) {best=value;pick={seed,v.phase};}
    }
    if(pick.phase>=0) {
        slack[slot]=best;
        picks[slot]=pick;
    }
}
extern "C" int dsta_choose_endpoint(int n,int h,const int* head,const EndpointOp* ops,CheckBank b,
                                    PickView v,double* slack,Pick* picks) {
    if(n) choose_endpoint<<<(n+127)/128,128>>>(n,h,head,ops,b,v,slack,picks);
    return cudaGetLastError();
}
__global__ void pick_rf(int n,const int* ids,const double* slack,const Pick* both,Pick* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=2*n) return;
    int pin=i/2,h=i%2,j=2*(h*n+pin);
    j+=slack[j+1]<slack[j];
    out[2*(ids?ids[pin]:pin)+h]=slack[j]<0.?both[j]:Pick{};
}
extern "C" int dsta_pick_rf(int n,const int* ids,const double* slack,const Pick* both,Pick* out) {
    if(n) pick_rf<<<(2*n+127)/128,128>>>(n,ids,slack,both,out);
    return cudaGetLastError();
}

__global__ void score_checks(int n,int checks,int hold,const EndpointOp* ops,CheckBank b,const double* chosen,
                             const double* at,const double* slew,double* slack) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n) return;
    const auto op=ops[i];int v=op.pin;
    const double* src=at+size_t(v)*(hold?1:b.cols);
    double result;
    if(i<checks) {
        double arr=chosen[i];
        double m=op.table<0?op.margin:lookup(op.table,slew[v],op.slew,b.xs,b.ys,b.zs,b.sizes,b.nx,b.ny,true);
        double x=hold?arr-op.capture+op.span-b.unc:op.capture+op.span-arr-b.unc;
        if(!hold && b.cols==3) x=fmin(x,b.in_budget-src[1]);
        result=x-m;
        if(isfinite(op.open)) result=fmin(result,fmax(0.,op.open+op.span-op.window-arr-b.unc));
    } else if(b.cols==3) {
        result=hold?INFINITY:fmin(b.out_reg-src[2],b.out_pi-src[1]);
    } else {
        result=hold?src[0]-op.capture+op.span-b.unc:op.capture-src[0]-b.unc;
    }
    if(!isfinite(result)) return;
    auto* ptr=reinterpret_cast<unsigned long long*>(slack+op.index);
    auto old=atomicCAS(ptr,0ULL,0ULL);
    while(result<__longlong_as_double(old)) {
        auto seen=atomicCAS(ptr,old,__double_as_longlong(result));
        if(seen==old) break;old=seen;
    }
}
extern "C" int dsta_score(int n,int checks,int hold,const EndpointOp* ops,CheckBank b,const double* chosen,
                          const double* at,const double* slew,double* slack) {
    if(n) score_checks<<<(n+127)/128,128>>>(n,checks,hold,ops,b,chosen,at,slew,slack);return cudaGetLastError();
}
// Coalesce reads and compute endpoint minima in parallel. Keep the last
// accumulation ordered by pin so TNS stays bit-exact with the CPU pullback.
__global__ void objective_summary(int pins,const double* slack,double* metrics) {
    constexpr int batch=256;
    __shared__ double worst[batch];
    int h=blockIdx.x, lane=threadIdx.x;
    int count=0, rf=0;
    double wns=0., tns=0.;
    for(int base=0;base<pins;base+=batch) {
        int i=base+lane;
        if(i<pins) {
            int j=2*(h*pins+i);
            double a=slack[j], b=slack[j+1];
            worst[lane]=fmin(0.,fmin(a,b));
            wns=fmin(wns,worst[lane]);
            rf+=isfinite(a)+isfinite(b);
            if(!h) count+=isfinite(a)||isfinite(b)||isfinite(slack[j+2*pins])||isfinite(slack[j+2*pins+1]);
        }
        __syncthreads();
        if(!lane) for(int k=0;k<min(batch,pins-base);++k) tns+=worst[k];
        __syncthreads();
    }
    __shared__ int valid[batch], timed[batch];
    valid[lane]=rf;
    timed[lane]=count;
    worst[lane]=wns;
    for(int step=batch/2;step;step/=2) {
        __syncthreads();
        if(lane<step) {
            worst[lane]=fmin(worst[lane],worst[lane+step]);
            valid[lane]+=valid[lane+step];
            timed[lane]+=timed[lane+step];
        }
    }
    if(!lane) {
        metrics[3*h]=worst[0];
        metrics[3*h+1]=tns;
        metrics[3*h+2]=valid[0];
        if(!h) metrics[6]=timed[0];
    }
}
extern "C" int dsta_objectives(int pins,const double* slack,double* metrics) {
    objective_summary<<<2,256>>>(pins,slack,metrics);return cudaGetLastError();
}

__device__ __forceinline__ void electrical_reduce_step(ElectricView v,int n,const int* slots) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=2*n) return;
    int h=i%2,k=slots[i/2],node=v.nodes[2*k],best=-1;double slew=h?INFINITY:-INFINITY;
    const auto* samples=static_cast<const ArcSample*>(v.samples);
    for(Index j=v.row[k];j<v.row[k+1];j++) if(!v.skip[j]) {
        double x=samples[2*j+h].value.slew;
        if(h?x<slew:x>slew){slew=x;best=j;}
    }
    rcmodel::Drive wave{};
    if(best>=0 && v.arcs[6LL*best+2]>=0) wave=samples[2LL*best+h].drive;
    auto* waves=static_cast<rcmodel::Drive*>(h?v.ew:v.lw);
    if(v.changed) update_wave(2*node+h,v.changed,(h?v.es:v.ls)[node],slew,waves[node],wave);
    (h?v.es:v.ls)[node]=best<0?NAN:slew;
    waves[node]=wave;
    if(v.parent) v.parent[2*node+h]=best;
}
__global__ void electrical_reduce(ElectricView v,int n,const int* slots)  {
    electrical_reduce_step(v,n,slots);
}
// Graph nodes keep only a descriptor pointer and a level index. Grids
// may be rounded up since the same kernels check actual per-level counts.
__global__ void batch_wave(const BatchPlan* plan,int level) {
    auto x=plan->levels[level];
    auto& v=plan->electric;
    electrical_step(0,x.edges,v.nx,v.ny,4,v.nets,v.dst,plan->arc_ids+x.first,v.arcs,v.wire,
                    v.xs,v.ys,v.zs,v.sizes,v.cap,v.ls,v.es,v.ls,v.es,static_cast<ArcSample*>(v.samples),
                    static_cast<rcmodel::Drive*>(v.lw),static_cast<rcmodel::Drive*>(v.ew),v.changed);
}
__global__ void batch_slew(const BatchPlan* plan,int level) {
    auto x=plan->levels[level];
    electrical_reduce_step(plan->electric,x.count,plan->slots+x.start);
}
template<int K>
__global__ void batch_time(const BatchPlan* plan,int level) {
    auto x=plan->levels[level];
    auto& v=plan->electric;
    auto& a=plan->state;
    propagate_step<K,false>(x.count,v.nx,v.ny,plan->budget,v.nets,v.nodes,v.row,plan->slots+x.start,
        v.arcs,v.wire,v.xs,v.ys,v.zs,v.sizes,v.cap,nullptr,plan->shift,nullptr,a.at,a.early,v.ls,v.es,
        a.tags,a.early_tags,nullptr,nullptr,a.extra,a.early_extra,static_cast<rcmodel::Drive*>(v.lw),
        static_cast<rcmodel::Drive*>(v.ew),static_cast<ArcSample*>(v.samples),v.parent,nullptr,v.changed);
}
extern "C" int dsta_batch_schedule(const BatchPlan* plan,int n,const int* grids,int width,void* stream) {
    auto s=static_cast<cudaStream_t>(stream);
    for(int i=0;i<n;i++) {
        int waves=grids[2*i],blocks=grids[2*i+1];
        if(waves) batch_wave<<<waves,128,0,s>>>(plan,i);
        switch(width) {
        case 0: batch_slew<<<blocks,128,0,s>>>(plan,i);break;
        case 1: batch_time<1><<<blocks,128,0,s>>>(plan,i);break;
        case 2: batch_time<2><<<blocks,128,0,s>>>(plan,i);break;
        case 4: batch_time<4><<<blocks,128,0,s>>>(plan,i);break;
        case 8: batch_time<8><<<blocks,128,0,s>>>(plan,i);break;
        case 16: batch_time<16><<<blocks,128,0,s>>>(plan,i);break;
        default: return cudaErrorInvalidValue;
        }
    }
    return cudaGetLastError();
}
extern "C" int dsta_electric_level(ElectricView v,int n,const int* slots,int edges,const Index* subset) {
    if(edges) electrical<<<(2*edges+127)/128,128>>>(0,edges,v.nx,v.ny,4,v.nets,v.dst,subset,
        v.arcs,v.wire,v.xs,v.ys,v.zs,v.sizes,v.cap,v.ls,v.es,v.ls,v.es,static_cast<ArcSample*>(v.samples),
        static_cast<rcmodel::Drive*>(v.lw),static_cast<rcmodel::Drive*>(v.ew),v.changed);
    if(n) electrical_reduce<<<(2*n+127)/128,128>>>(v,n,slots);
    return cudaGetLastError();
}

__global__ void update_arcs(int count,const ArcUpdate* changes,Index* edges,double* wire,
                            LocalPartial* partial,const int* slots) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    auto x=changes[i];
    if (x.source>=0) {
        edges[6LL*x.index]=x.source;
        edges[6LL*x.index+1]=x.net;
        edges[6LL*x.index+4]=x.tag;
        wire[4LL*x.index+2]=x.scale;
        wire[4LL*x.index+3]=x.shift;
    }
    edges[6LL*x.index+2]=x.delay_table;
    edges[6LL*x.index+3]=x.slew_table;
    wire[4LL*x.index]=x.late;
    wire[4LL*x.index+1]=x.early;
    if (slots) for(int h=0;h<2;++h) {
        int id=slots[2*x.index+h];
        if(id>0) partial[id-1].gate=-1;
    }
}
extern "C" int dsta_update_arcs(int n,const ArcUpdate* changes,Index* edges,double* wire,
                            LocalPartial* partial,const int* slots) {
    if(n) update_arcs<<<(n+127)/128,128>>>(n,changes,edges,wire,partial,slots);
    return cudaGetLastError();
}

#include "native_groups.cuh"

__global__ void candidate_arcs(int n,const int* original,const CandidateArc* mapping,const CandidatePatch* patch,
                               const Index* edges,const double* wire,Index* local,double* waves) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    auto a=mapping[i];
    auto* src=edges+6LL*original[i];
    auto* dest=local+6LL*i;
    dest[0]=a.source;dest[1]=a.net;dest[5]=i;
    auto* edit=a.patch<0?nullptr:patch+a.patch;
    dest[2]=edit?edit->delay:src[2];
    dest[3]=dest[2]<0?a.wave_range:(edit?edit->slew:src[3]);
    // A launch can share a table edit but retains its phase-specific tag.
    dest[4]=edit && edit->tag!=INT64_MAX?edit->tag:src[4];
    if(waves) for(int k=0;k<4;k++)
        waves[4LL*i+k]=edit?edit->wire[k]:wire[4LL*original[i]+k];
}
extern "C" int dsta_candidate_arcs(int n,const int* original,const CandidateArc* mapping,const CandidatePatch* patch,
                                   const Index* edges,const double* wire,Index* local,double* waves) {
    if(n) candidate_arcs<<<(n+127)/128,128>>>(n,original,mapping,patch,edges,wire,local,waves);
    return cudaGetLastError();
}
__global__ void candidate_caps(int n,int total,const int* ids,const double* src,double* dst) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) for(int h=0;h<20;h++) dst[size_t(h)*n+i]=src[size_t(h)*total+ids[i]];
}
__global__ void candidate_overrides(int n,int count,const CandidateNet* edits,double* dst) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) for(int h=0;h<20;h++) dst[size_t(h)*n+edits[i].id]=edits[i].caps[h];
}
extern "C" int dsta_candidate_caps(int n,int total,const int* ids,const double* src,int count,
                                   const CandidateNet* edits,double* dst) {
    if(n) candidate_caps<<<(n+127)/128,128>>>(n,total,ids,src,dst);
    if(count) candidate_overrides<<<(count+127)/128,128>>>(n,count,edits,dst);
    return cudaGetLastError();
}
