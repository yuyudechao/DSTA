// Sparse TNS pullback. Walk retained paths instead of scheduling every RF
// node for every group. All phases share graph-slew electrical samples.
#pragma once
// Candidate RF arcs occupy a disjoint suffix. Switch to the nominal
// graph as soon as either an arrival or a slew chain leaves the edited cone.
__device__ int original_pin(const PullOverlay& view,int pin) {
    return 2*view.pins[pin/2]+pin%2;
}
__device__ int packed_arc(const PullPlan& p,int j,bool local,int mode) {
    if(j<0 || !local) return j;
    auto* a=p.phases[0].local[mode].edges+6LL*j;
    // A delay-only edit on a boundary wire retains its nominal waveform.
    // Bypassing a buffer can instead reconnect that sink directly to a PI.
    // A PI has no slot either, but the old driver Jacobian no longer applies.
    if(a[2]<0 && p.overlay.slots[a[0]]<0) {
        int base=p.overlay.original[j];
        if(p.phases[0].base[mode].edges[6LL*base]==original_pin(p.overlay,a[0]))
            return base;
    }
    return p.arcs+j;
}
__device__ int slew_arc(const PullPlan& p,int pin,bool local,int mode) {
    if(local && p.overlay.slots[pin]<0) {
        pin=original_pin(p.overlay,pin);
        local=false;
    }
    const auto& v=local?p.phases[0].local[mode]:p.phases[0].base[mode];
    return packed_arc(p,v.slew_parent[2*pin+mode],local,mode);
}
__global__ void group_trace(const PullPlan* plan,int phase) {
    const auto& p=*plan;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int group=i/32,h=i%2,off=i%32/2;
    if(group>=p.groups) return;
    const auto& job=p.jobs[group];
    int id=16*job.original+off;
    if(id>=p.endpoints) return;
    int local=job.local[off];
    const auto& pick=local<0?p.picks[2*id+h]:p.overlay.picks[2*local+h];
    if(pick.phase!=phase) return;
    atomicAdd(p.control+5,1);
    auto s=pick.seed;
    const auto& views=p.phases[phase];
    const auto& data=views.base[h];
    const auto& capture=views.base[1-h];
    int op=2*group+h;
    auto emit=[&](int j,int mode,double weight,bool slew) {
        if(j<0 || !weight) return;
        int pos=atomicAdd(p.control,1);
        if(pos<p.max_tasks) p.tasks[pos]={2*j+mode,slew?~op:op,weight};
    };
    auto path=[&](const ReverseView& v,int pin,int rank,int clock,double weight,bool trial) {
        if(!weight) return;
        for(;;) {
            if(trial && p.overlay.slots[pin]<0) {
                pin=original_pin(p.overlay,pin);
                trial=false;
            }
            int k=(trial?p.overlay.slots:p.slots)[pin];
            if(k<0) break;
            const auto& view=trial?views.local[v.mode]:v;
            int parent=0,lane=rank>=0?rank:v.width-1-rank;
            int j=clock<0?reverse_winner(view,k,pin,lane,parent):v.clock_parent[clock][2*pin+v.mode];
            if(j<0) break;
            emit(packed_arc(p,j,trial,v.mode),v.mode,weight,false);
            const auto* a=view.edges+6LL*j;
            if(rank==-2 && a[4] && a[4]!=-2) break;
            pin=a[0];rank=parent;
        }
    };
    path(data,s.pin,s.rank,-1,s.weight,local>=0);
    if(s.clock>=0 && s.rank>=0) path(capture,s.clock,0,s.side,-s.weight,false);
    if(s.common>=0) {
        double diff=retained(data,s.common,0)-retained(capture,s.common,0);
        double weight=s.cross>=0?s.credit:double((diff>0.)-(diff<0.));
        path(data,s.common,0,s.cross,weight,false);
        path(capture,s.common,0,s.cross,-weight,false);
    }
    if(s.table>=0) {
        const auto& source=local>=0?views.local[h]:data;
        emit(slew_arc(p,s.pin,local>=0,h),h,constraint_seed(s,source,capture,false),true);
        emit(capture.slew_parent[2*s.clock+capture.mode],capture.mode,constraint_seed(s,source,capture,true),true);
    }
}

// Each claimed arc discovers the rest of its slew chain. A delay seed
// may start a second chain when its wire selects a different gate.
__device__ void discover_slew(const PullPlan& p,int lane) {
    int mode=lane&1;
    while(lane>=0) {
        if(atomicCAS(p.index+lane,0,-1)) return;
        int pos=atomicAdd(p.control+1,1);
        p.list[pos]=lane;
        atomicExch(p.index+lane,pos+1);
        bool local=lane/2>=p.arcs;
        int j=lane/2-(local?p.arcs:0);
        const auto& v=local?p.phases[0].local[mode]:p.phases[0].base[mode];
        int gate=waveform_gate(v,j,true);
        if(gate<0) return;
        int next=slew_arc(p,v.edges[6LL*gate],local,mode);
        lane=next<0?-1:2*next+mode;
    }
}
__global__ void group_discover(const PullPlan* plan) {
    const auto& p=*plan;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=p.control[0] || p.control[0]>p.max_tasks) return;
    int lane=p.tasks[i].lane,mode=lane&1;
    discover_slew(p,lane);
    if(p.tasks[i].op<0) return;
    bool local=lane/2>=p.arcs;
    int j=lane/2-(local?p.arcs:0);
    const auto& v=local?p.phases[0].local[mode]:p.phases[0].base[mode];
    int gate=waveform_gate(v,j,false);
    if(gate<0 || gate==waveform_gate(v,j,true)) return;
    int next=slew_arc(p,v.edges[6LL*gate],local,mode);
    if(next>=0) discover_slew(p,2*next+mode);
}
__global__ void group_partials(const PullPlan* plan) {
    const auto& p=*plan;
    int i=blockIdx.x*(blockDim.x/4)+threadIdx.x/4;
    if(i>=p.control[1] || p.control[1]>p.max_partials) return;
    int lane=p.list[i],mode=lane&1;
    bool local=lane/2>=p.arcs;
    int j=lane/2-(local?p.arcs:0);
    const auto& v=local?p.phases[0].local[mode]:p.phases[0].base[mode];
    int dg=waveform_gate(v,j,false),sg=waveform_gate(v,j,true);
    int dest=(local?p.overlay.dst:p.dst)[j];
    auto d=reverse_partial<true>(v,j,dest,dg);
    auto s=d;
    if(sg!=dg) {
        // The two evaluations share one Jacobian cache slot.
        __syncwarp(15u<<(threadIdx.x&28));
        s=reverse_partial<true>(v,j,dest,sg);
    }
    if(threadIdx.x%4) return;
    if(dg<0) {p.partials[i]={-1,-1,-1,0.,0.,0.,0.};return;}
    auto parent=[&](int gate) {
        int next=slew_arc(p,v.edges[6LL*gate],local,mode);
        return next<0?-1:2*next+mode;
    };
    int net=v.edges[6LL*dg+1];
    if(local) net=p.overlay.nets[net];
    p.partials[i]={parent(dg),parent(sg),net,d.dx_delay,s.dx_slew,d.dy_delay,s.dy_slew};
}
__global__ void group_clear(const PullPlan* plan) {
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<plan->control[1];i+=blockDim.x*gridDim.x)
        plan->index[plan->list[i]]=0;
}

// Zero is the empty key. A failed probe never commits a partial update:
// the host retries the reduction with a larger temporary table.
__device__ void group_add(GradientRow* rows,int stride,int coord,int h,double weight,int* retry) {
    if(!weight) return;
    unsigned x=unsigned(coord)+1;
    x^=x>>16;x*=0x7feb352du;x^=x>>15;
    for(int k=0;k<128;k++) {
        auto& r=rows[(x+k)&(stride-1)];
        int id=atomicCAS(&r.id,0,coord+1);
        if(!id || id==coord+1) {
            atomicAdd(h?&r.hold:&r.setup,weight);
            return;
        }
    }
    atomicExch(retry,1);
}
__global__ void group_reduce(const PullPlan* plan) {
    const auto& p=*plan;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=p.control[0] || p.control[0]>p.max_tasks || p.control[1]>p.max_partials) return;
    auto t=p.tasks[i];
    bool slew=t.op<0;
    int op=slew?~t.op:t.op,h=op&1;
    auto* rows=p.table+size_t(op/2)*p.stride;
    if(!slew) {
        int j=t.lane/2;
        if(j>=p.arcs) j=p.overlay.original[j-p.arcs];
        group_add(rows,p.stride,p.nets+p.phases[0].base[0].edges[6LL*j+5],h,t.weight,p.control+2);
    }
    while(t.lane>=0 && t.weight) {
        const auto& d=p.partials[p.index[t.lane]-1];
        if(d.net<0) break;
        group_add(rows,p.stride,d.net,h,t.weight*(slew?d.dy_slew:d.dy_delay),p.control+2);
        t.weight*=slew?d.dx_slew:d.dx_delay;
        t.lane=slew?d.slew_parent:d.delay_parent;slew=true;
    }
}
__device__ bool group_nonzero(const GradientRow& r) {return r.id && (r.setup || r.hold);}
__global__ void group_counts(const PullPlan* p) {
    int g=blockIdx.x;
    if(g>=p->groups) return;
    __shared__ int count;
    if(!threadIdx.x) count=0;
    __syncthreads();
    int total=0;
    for(int i=threadIdx.x;i<p->stride;i+=blockDim.x) total+=group_nonzero(p->table[size_t(g)*p->stride+i]);
    atomicAdd(&count,total);
    __syncthreads();
    if(!threadIdx.x) p->counts[g]=count;
}
// Captured kernels only retain the address of a session-owned descriptor.
// Task lengths are device counters, including on a workspace growth retry.
extern "C" int dsta_pull_schedule(const PullPlan* p,int phases,int groups,int tasks,int partials,void* stream) {
    auto s=static_cast<cudaStream_t>(stream);
    for(int phase=0;phase<phases;phase++) group_trace<<<(groups+3)/4,128,0,s>>>(p,phase);
    group_discover<<<(tasks+127)/128,128,0,s>>>(p);
    group_partials<<<(partials+31)/32,128,0,s>>>(p);
    group_reduce<<<(tasks+127)/128,128,0,s>>>(p);
    group_clear<<<(partials+127)/128,128,0,s>>>(p);
    group_counts<<<groups,128,0,s>>>(p);
    return cudaGetLastError();
}

__device__ GradientRow group_value(GroupTotals t,int id) {
    if(id<t.nets) return {id,t.loads[id],t.loads[t.nets+id]};
    int j=id-t.nets;
    return {id,t.delays[j],t.delays[t.arcs+j]};
}
__device__ void compensated_add(double* high,double* low,double w) {
    double a=atomicAdd(high,w),b=a+w,z=b-a;
    atomicAdd(low,(a-(b-z))+(w-z));
}
// Every candidate owns a disjoint sparse accumulator. Several groups may
// contribute to the same row, even across different chunks of the batch.
__global__ void trial_merge(int stride,const GradientRow* table,const GroupUpdate* updates,
                            const GroupJob* jobs,const TrialTable* targets) {
    int g=blockIdx.x;
    auto u=updates[g];
    auto t=targets[jobs[g].trial];
    for(int i=threadIdx.x;i<u.old_count+stride;i+=blockDim.x) {
        bool old=i<u.old_count;
        auto r=old?u.old_rows[i]:table[size_t(g)*stride+i-u.old_count];
        if(!old) {
            if(!group_nonzero(r)) continue;
            --r.id;
        }
        unsigned x=unsigned(r.id)+1;
        x^=x>>16;x*=0x7feb352du;x^=x>>15;
        for(int k=0;;++k) {
            if(k==128) {atomicExch(t.retry,1);break;}
            auto& b=t.buckets[(x+k)&(t.stride-1)];
            int key=atomicCAS(&b.key,0,r.id+1);
            if(key && key!=r.id+1) continue;
            for(int h=0;h<2;++h) {
                double w=h?r.hold:r.setup;
                if(!w) continue;
                compensated_add(b.high+h,b.low+h,old?-w:w);
                atomicAdd(b.support+h,old?-1:1);
            }
            break;
        }
    }
}
extern "C" int dsta_trial_merge(int n,int stride,const GradientRow* table,const GroupUpdate* updates,
                               const GroupJob* jobs,const TrialTable* targets) {
    trial_merge<<<n,128>>>(stride,table,updates,jobs,targets);
    return cudaGetLastError();
}
__global__ void trial_finish(const TrialTable* targets,GroupTotals t) {
    auto u=targets[blockIdx.y];
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<u.stride;i+=blockDim.x*gridDim.x) {
        auto& b=u.buckets[i];
        if(!b.key) continue;
        int id=b.key-1;
        auto base=group_value(t,id);
        double out[2];
        for(int h=0;h<2;h++) {
            if(id>=t.nets) out[h]=(h?base.hold:base.setup)+b.high[h]+b.low[h];
            else {
                int k=h*t.nets+id;
                double a=t.high[k],w=b.high[h],s=a+w,z=s-a;
                out[h]=(t.support[k]+b.support[h])?s+(((a-(s-z))+(w-z))+t.low[k]+b.low[h]):0.;
            }
        }
        if(out[0]!=base.setup || out[1]!=base.hold)
            u.rows[atomicAdd(u.count,1)]={id,out[0],out[1]};
    }
}
extern "C" int dsta_trial_finish(int n,int max_stride,const TrialTable* targets,GroupTotals t) {
    trial_finish<<<dim3(min(512,(max_stride+127)/128),n),128>>>(targets,t);
    return cudaGetLastError();
}
__device__ void group_mark(GroupTotals t,int id) {
    if(!atomicExch(t.marked+id,1)) t.prior[atomicAdd(t.nchanged,1)]=group_value(t,id);
}
__global__ void group_snapshot(int stride,const GradientRow* table,const GroupUpdate* groups,GroupTotals t) {
    int g=blockIdx.x;
    auto u=groups[g];
    for(int i=threadIdx.x;i<u.old_count;i+=blockDim.x) group_mark(t,u.old_rows[i].id);
    for(int i=threadIdx.x;i<stride;i+=blockDim.x) {
        auto r=table[size_t(g)*stride+i];
        if(group_nonzero(r)) group_mark(t,r.id-1);
    }
}
__device__ void group_apply(GroupTotals t,GradientRow r,int sign) {
    for(int h=0;h<2;h++) {
        double w=sign*(h?r.hold:r.setup);
        if(!w) continue;
        if(r.id>=t.nets) {
            atomicAdd(t.delays+h*t.arcs+r.id-t.nets,w);
        } else {
            int i=h*t.nets+r.id;
            // Recover the rounding residual of each atomic FP64 addition.
            // Clear both components when the last supporting group vanishes.
            compensated_add(t.high+i,t.low+i,w);
            atomicAdd(t.support+i,sign);
        }
    }
}
__global__ void group_replace(int stride,const GradientRow* table,const GroupUpdate* groups,GroupTotals t) {
    int g=blockIdx.x;
    auto u=groups[g];
    __shared__ int count;
    if(!threadIdx.x) count=0;
    for(int i=threadIdx.x;i<u.old_count;i+=blockDim.x) group_apply(t,u.old_rows[i],-1);
    __syncthreads(); // Buffer can be overwritten in place once all old rows were read.
    for(int i=threadIdx.x;i<stride;i+=blockDim.x) {
        auto r=table[size_t(g)*stride+i];
        if(!group_nonzero(r)) continue;
        --r.id;
        u.new_rows[atomicAdd(&count,1)]=r;
        group_apply(t,r,1);
    }
}
__global__ void group_publish(GroupTotals t,GroupDelta* delta,int* count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=*t.nchanged) return;
    auto old=t.prior[i];
    t.marked[old.id]=0;
    if(old.id<t.nets) for(int h=0;h<2;h++) {
        int k=h*t.nets+old.id;
        if(!t.support[k]) t.high[k]=t.low[k]=0.;
        t.loads[k]=t.high[k]+t.low[k];
    }
    auto now=group_value(t,old.id);
    int id=old.id<t.nets?old.id:old.id-t.nets;
    auto* word=t.active+id/32+(old.id<t.nets?0:(t.nets+31)/32);
    unsigned bit=1u<<(id&31);
    if(now.setup || now.hold) atomicOr(word,bit);
    else atomicAnd(word,~bit);
    if(delta && (old.setup!=now.setup || old.hold!=now.hold)) delta[atomicAdd(count,1)]={old,now};
}
extern "C" int dsta_group_commit(int n,int stride,const GradientRow* table,const GroupUpdate* groups,
                                GroupTotals t,int upper,GroupDelta* delta,int* count) {
    group_snapshot<<<n,128>>>(stride,table,groups,t);
    group_replace<<<n,128>>>(stride,table,groups,t);
    if(upper) group_publish<<<(upper+127)/128,128>>>(t,delta,count);
    return cudaGetLastError();
}

// A persistent bitmap tracks the union of nonzero setup and hold IDs.
// Pack ordered NumPy columns directly without a host sort or dense download.
__device__ int group_warp_prefix(int n) {
    for(int d=1;d<32;d*=2) {
        int x=__shfl_up_sync(0xffffffffu,n,d);
        if((threadIdx.x&31)>=d) n+=x;
    }
    return n;
}
__global__ void group_tiles(int words,const unsigned* active,int* offsets) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int sum=group_warp_prefix(i<words?__popc(active[i]):0);
    __shared__ int count;
    if(!threadIdx.x) count=0;
    __syncthreads();
    if((threadIdx.x&31)==31) atomicAdd(&count,sum);
    __syncthreads();
    if(!threadIdx.x) offsets[blockIdx.x]=count;
}
__global__ void group_scan(int n,int* offsets,int* total) {
    int base=0;
    for(int first=0;first<n;first+=32) {
        int i=first+threadIdx.x;
        int value=i<n?offsets[i]:0;
        int sum=group_warp_prefix(value);
        if(i<n) offsets[i]=base+sum-value;
        base+=__shfl_sync(0xffffffffu,sum,31);
    }
    if(!threadIdx.x) *total=base;
}
extern "C" int dsta_group_offsets(int n,const unsigned* active,int* offsets,int* total) {
    int words=(n+31)/32,tiles=(words+255)/256;
    if(tiles) group_tiles<<<tiles,256>>>(words,active,offsets);
    group_scan<<<1,32>>>(tiles,offsets,total);
    return cudaGetLastError();
}
__global__ void group_pack(int n,const unsigned* active,const int* offsets,const double* values,
                           int count,int* ids,double* output) {
    int i=blockIdx.x*blockDim.x+threadIdx.x,warp=threadIdx.x/32;
    unsigned mask=i<(n+31)/32?active[i]:0;
    int own=__popc(mask),sum=group_warp_prefix(own);
    __shared__ int start[8];
    if((threadIdx.x&31)==31) start[warp]=sum;
    __syncthreads();
    if(!threadIdx.x) {
        int pos=offsets[blockIdx.x];
        for(int k=0;k<8;k++) {int x=start[k];start[k]=pos;pos+=x;}
    }
    __syncthreads();
    int pos=start[warp]+sum-own;
    for(;mask;mask&=mask-1,++pos) {
        int id=32*i+__ffs(mask)-1;
        ids[pos]=id;
        output[pos]=values[id];
        output[pos+count]=values[id+n];
    }
}
extern "C" int dsta_group_pack(int n,const unsigned* active,const int* offsets,const double* values,
                               int count,int* ids,double* output) {
    if(count) group_pack<<<(n+8191)/8192,256>>>(n,active,offsets,values,count,ids,output);
    return cudaGetLastError();
}

__global__ void trial_scatter(int n,const GradientRow* rows,int split,int nets,int arcs,
                              double* load,double* delay) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    auto r=rows[i];
    bool net=r.id<split;
    int j=net?r.id:r.id-split,size=net?nets:arcs;
    if(j<size) {
        auto* out=net?load:delay;
        out[j]=r.setup;
        out[j+size]=r.hold;
    }
}
extern "C" int dsta_trial_scatter(int n,const GradientRow* rows,int split,int nets,int arcs,
                                  double* loads,double* delays) {
    if(n) trial_scatter<<<(n+127)/128,128>>>(n,rows,split,nets,arcs,loads,delays);
    return cudaGetLastError();
}

// Cold build has no old rows, consumer delta or active bitmap to maintain.
// Accumulate once per group and publish the complete support in one pass.
extern "C" int dsta_group_start(int n,int stride,const GradientRow* table,const GroupUpdate* groups,GroupTotals t) {
    group_replace<<<n,128>>>(stride,table,groups,t);
    return cudaGetLastError();
}
__global__ void group_finalize(GroupTotals t) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int net_words=(t.nets+31)/32;
    bool net=i/32<net_words;
    int id=net?i:i-32*net_words;
    bool active=false;
    if(net && id<t.nets) {
        for(int h=0;h<2;h++) {
            int j=h*t.nets+id;
            t.loads[j]=t.high[j]+t.low[j];
            active|=t.loads[j]!=0.;
        }
    } else if(!net && id<t.arcs) active=t.delays[id] || t.delays[t.arcs+id];
    unsigned bits=__ballot_sync(0xffffffffu,active);
    if(!(i&31) && i/32<net_words+(t.arcs+31)/32) t.active[i/32]=bits;
}
extern "C" int dsta_group_finalize(GroupTotals t) {
    int words=(t.nets+31)/32+(t.arcs+31)/32;
    if(words) group_finalize<<<(words+7)/8,256>>>(t);
    return cudaGetLastError();
}

// Pack net IDs from the front and delay IDs from the back. Two counters
// delimit the columns without copying any sparse coordinate to the host.
__global__ void sparse_pack(const SparseSource* jobs,GroupTotals base,SparseOutput out) {
    auto job=jobs[blockIdx.y];
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<job.count;i+=gridDim.x*blockDim.x) {
        auto r=job.rows[i],old=group_value(base,r.id);
        bool edge=r.id>=base.nets;
        int k=atomicAdd(out.counts+int(edge),1);
        if(edge) k=out.size-1-k;
        out.keys[k]=edge?r.id-base.nets:r.id;
        out.owners[k]=job.trial;
        out.values[2LL*k]=r.setup;out.values[2LL*k+1]=r.hold;
        out.change[2LL*k]=r.setup-old.setup;out.change[2LL*k+1]=r.hold-old.hold;
    }
}
extern "C" int dsta_sparse_pack(int n,const SparseSource* jobs,GroupTotals base,SparseOutput out) {
    if(n && out.size) sparse_pack<<<dim3(min(64,(out.size+127)/128),n),128>>>(jobs,base,out);
    return cudaGetLastError();
}
// Wide/clock trials take the scalar path. Compare the two resident totals
// directly so these candidates preserve the same sparse GPU contract.
__global__ void sparse_diff(GroupTotals base,GroupTotals trial,int capacity,GradientRow* rows,int* count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=base.nets+base.arcs) return;
    auto a=group_value(base,i),b=group_value(trial,i);
    if(a.setup!=b.setup || a.hold!=b.hold) {
        int k=atomicAdd(count,1);
        if(k<capacity) rows[k]=b;
    }
}
extern "C" int dsta_sparse_diff(GroupTotals base,GroupTotals trial,int capacity,GradientRow* rows,int* count) {
    if(base.nets+base.arcs) sparse_diff<<<(base.nets+base.arcs+255)/256,256>>>(base,trial,capacity,rows,count);
    return cudaGetLastError();
}
