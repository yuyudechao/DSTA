// Only group membership, invalidation and allocation metadata live on the
// host. Each cached list, the running gradients and all adjoints stay on GPU.
#pragma once
struct GpuTnsCache {
    static constexpr int width=TnsCache::width,chunk=256;
    struct Group {
        shared_ptr<GPU<GradientRow>> owner;
        GradientRow* rows=nullptr;
        int count=0,capacity=0;
        bool dirty=false;
    };
    vector<Group> groups;
    vector<int> pending;
    bool ready=false,previous_delta=false,initializing=false;
    size_t cached_rows=0;
    int stride=1024;
    ResidentReverse result;
    unique_ptr<GPU<double>> high,low;
    unique_ptr<GPU<int>> support,marked,slots,index,list,counts,control;
    unique_ptr<GPU<unsigned>> active_ids;
    unique_ptr<GPU<int>> offsets,export_ids;
    unique_ptr<GPU<double>> export_values;
    unique_ptr<GPU<GroupJob>> jobs_gpu;
    unique_ptr<GPU<PullPhase>> phase_gpu;
    unique_ptr<GPU<PullPlan>> descriptor;
    unique_ptr<GPU<TrialBucket>> buckets;
    unique_ptr<GPU<TrialTable>> targets;
    unique_ptr<GPU<GradientRow>> trial_rows;
    unique_ptr<GPU<int>> trial_counts;
    vector<PullPhase> base_views;
    map<array<int,4>,cudaGraphExec_t> graphs;
    // Forward grids depend on the candidate cones. Keep only a small set
    // of recently used shapes so heterogeneous batches bound graph memory.
    struct ForwardGraph { cudaGraphExec_t exec=nullptr;size_t last=0; };
    map<vector<int>,ForwardGraph> forward_graphs;
    unique_ptr<GPU<BatchPlan>> forward_plan;
    unique_ptr<GPU<BatchLevel>> forward_levels;
    size_t stamp=0;
    cudaStream_t capture_stream=nullptr;
    map<int,pair<int,int>> capacities;
    ~GpuTnsCache() {
        for(auto& entry:graphs) cudaGraphExecDestroy(entry.second);
        for(auto& entry:forward_graphs) cudaGraphExecDestroy(entry.second.exec);
        if(capture_stream) cudaStreamDestroy(capture_stream);
    }
    unique_ptr<GPU<GroupTask>> tasks;
    unique_ptr<GPU<GroupPartial>> partials;
    unique_ptr<GPU<GradientRow>> table,prior;
    unique_ptr<GPU<GroupUpdate>> updates;
    unique_ptr<GPU<GroupDelta>> changes;
    struct Work {size_t seeds=0,tasks=0,partials=0,visited=0;int captures=0,replays=0;};
    using Deltas=map<int,GroupDelta>;

    void invalidate() {ready=false;previous_delta=false;}
    void touch(int endpoint) {
        if(!ready || endpoint<0) return;
        int i=endpoint/width;
        if(!groups[i].dirty) {
            groups[i].dirty=true;
            pending.push_back(i);
        }
    }
    template<class T>
    static GPU<T>& reserve(unique_ptr<GPU<T>>& buffer,size_t n) {
        if(!buffer || buffer->n<n) {
            buffer.reset();
            buffer=make_unique<GPU<T>>(n);
        }
        return *buffer;
    }
    template<class T>
    static void upload(unique_ptr<GPU<T>>& dst,const vector<T>& data) {
        if(!data.empty()) cu(cudaMemcpy(reserve(dst,data.size()).p,data.data(),data.size()*sizeof(T),
                                        cudaMemcpyHostToDevice));
    }
    static int read(const int* p) {
        int n;
        cu(cudaMemcpy(&n,p,sizeof(n),cudaMemcpyDeviceToHost));
        return n;
    }
    void reset(const Graph& g,const Schedule& s,size_t endpoints) {
        size_t nets=g.nets.size(),arcs=g.arcs.size();
        require(nets+arcs<INT_MAX && arcs<INT_MAX/2,"GPU TNS cache exceeds 32-bit coordinate range");
        groups.clear();
        groups.resize((endpoints+width-1)/width);
        pending.resize(groups.size());
        iota(pending.begin(),pending.end(),0);
        cached_rows=0;
        if(!slots) slots=make_unique<GPU<int>>(s.slot);
        reserve(result.loads,2*nets);
        reserve(result.delays,2*arcs).zero();
        reserve(high,2*nets).zero();reserve(low,2*nets).zero();
        reserve(support,2*nets).zero();
        reserve(marked,nets+arcs).zero();
        reserve(active_ids,(nets+31)/32+(arcs+31)/32);
        reserve(index,2*arcs).zero();reserve(list,2*arcs);
        reserve(control,6);reserve(descriptor,1);
        if(endpoints>100000) stride=max(stride,2048);
    }

    template<class Submit>
    void replay(cudaGraphExec_t& exec,Submit submit,Work& work) {
        if(!exec) {
            if(!capture_stream) cu(cudaStreamCreateWithFlags(&capture_stream,cudaStreamNonBlocking));
            cu(cudaStreamBeginCapture(capture_stream,cudaStreamCaptureModeThreadLocal));
            auto status=submit(capture_stream);
            cudaGraph_t trace=nullptr;
            auto end=cudaStreamEndCapture(capture_stream,&trace);
            if(status==cudaSuccess && end==cudaSuccess)
                status=cudaGraphInstantiateWithFlags(&exec,trace,0);
            if(trace) cudaGraphDestroy(trace);
            cu(status);cu(end);
            ++work.captures;
        } else ++work.replays;
        cu(cudaGraphLaunch(exec,nullptr));
    }
    void launch(bool graph,int phases,int bound,int nt,int np,Work& work) {
        auto submit=[&](cudaStream_t stream) {
            return cudaError_t(dsta_pull_schedule(descriptor->p,phases,bound,nt,np,stream));
        };
        if(!graph) {cu(submit(nullptr));return;}
        replay(graphs[{phases,bound,nt,np}],submit,work);
    }
    void forward(BatchPlan plan,const vector<BatchLevel>& levels,int k,Work& work) {
        if(levels.empty()) return;
        upload(forward_levels,levels);
        plan.levels=forward_levels->p;
        cu(cudaMemcpy(reserve(forward_plan,1).p,&plan,sizeof(plan),cudaMemcpyHostToDevice));
        vector<int> shape{k};
        shape.reserve(1+levels.size()*2);
        for(auto& x:levels) {
            shape.push_back((plan.budget&8)?0:(x.edges+63)/64);
            shape.push_back((x.count+63)/64);
        }
        auto& entry=forward_graphs[shape];
        entry.last=++stamp;
        if(forward_graphs.size()>8) {
            auto oldest=min_element(forward_graphs.begin(),forward_graphs.end(),
                                     [](auto& a,auto& b){return a.second.last<b.second.last;});
            cu(cudaGraphExecDestroy(oldest->second.exec));
            forward_graphs.erase(oldest);
        }
        replay(entry.exec,[&](cudaStream_t stream) {
            return cudaError_t(dsta_batch_schedule(forward_plan->p,levels.size(),shape.data()+1,k,stream));
        },work);
    }
    // Buckets keep the grid stable across edits. The sole captured pointer
    // is descriptor, whose allocation is fixed for this session.
    bool compute(const Graph& g,const Pick* picks,const int* dst,const PullOverlay& overlay,
                 const GroupJob* jobs,int n,Work& work,int* sizes) {
        int bound=1;
        while(bound<n) bound*=2;
        auto& [nt,np]=capacities.try_emplace(bound,2048*bound,1024*bound).first->second;
        size_t lanes=2*(g.arcs.size()+overlay.arcs);
        require(lanes<INT_MAX,"Batch exceeds packed arc range");
        if(index->n<lanes) {
            reserve(index,lanes+65536).zero();
            reserve(list,lanes+65536);
        }
        reserve(counts,max(chunk,n));
        cu(cudaMemcpy(reserve(jobs_gpu,max(chunk,n)).p,jobs,n*sizeof(GroupJob),cudaMemcpyHostToDevice));
        for(;;) {
            if(size_t(stride)*n>(1u<<22) && n>1) return false;
            reserve(tasks,nt);reserve(partials,np);
            reserve(table,size_t(n)*stride);
            control->zero();
            cu(cudaMemset(table->p,0,size_t(n)*stride*sizeof(GradientRow)));
            PullPlan plan{phase_gpu->p,picks,jobs_gpu->p,slots->p,dst,overlay,n,endpoint_count,
                          int(g.arcs.size()),int(g.nets.size()),stride,nt,np,tasks->p,partials->p,
                          index->p,list->p,control->p,counts->p,table->p};
            cu(cudaMemcpy(descriptor->p,&plan,sizeof(plan),cudaMemcpyHostToDevice));
            launch(g.cfg.cuda_graph,base_views.size(),bound,nt,np,work);
            auto c=control->get();
            require(c[0]>=0 && c[0]<INT_MAX/2 && c[1]>=0 && c[1]<INT_MAX/2,"Too many TNS terms");
            if(c[0]>nt) {nt=c[0]+c[0]/4;continue;}
            if(c[1]>np) {np=c[1]+c[1]/4;continue;}
            if(c[2]) {
                require(stride<INT_MAX/2,"TNS group exceeds device coordinate range");
                stride*=2;
                continue;
            }
            work.seeds+=c[5];work.tasks+=c[0];work.partials+=c[1];
            if(sizes) cu(cudaMemcpy(sizes,counts->p,n*sizeof(int),cudaMemcpyDeviceToHost));
            return true;
        }
    }
    int endpoint_count=0;
    static GroupJob job(int group,int trial=-1) {
        static_assert(width==16);
        GroupJob z{group,trial,{}};
        fill_n(z.local,width,-1);
        return z;
    }
    GroupTotals totals(const Graph& g) const {
        return {result.loads->p,result.delays->p,high->p,low->p,support->p,marked->p,control->p+3,
                active_ids->p,prior?prior->p:nullptr,int(g.nets.size()),int(g.arcs.size())};
    }
    void process(const Graph& g,const Pick* picks,const int* dst,int begin,int end,Work& work,Deltas* delta) {
        int n=end-begin;
        vector<GroupJob> requests;
        for(int i=begin;i<end;i++) requests.push_back(job(pending[i]));
        vector<int> sizes(n);
        if(!compute(g,picks,dst,{},requests.data(),n,work,sizes.data())) {
            int mid=begin+n/2;
            process(g,picks,dst,begin,mid,work,delta);
            process(g,picks,dst,mid,end,work,delta);
            return;
        }
        for(auto& j:requests) work.visited+=min(width,endpoint_count-j.original*width);
        int* ctl=control->p;
        // Grow lists geometrically. Unchanged groups keep their existing
        // allocations and the old rows remain valid through the commit.
        vector<GroupUpdate> jobs(n);
        size_t extra=0,upper=0;
        vector<int> capacity(n);
        for(int i=0;i<n;i++) {
            const auto& slot=groups[pending[begin+i]];
            upper+=slot.count+sizes[i];
            if(sizes[i]>slot.capacity) {
                capacity[i]=max(slot.capacity*2,((sizes[i]+sizes[i]/4+31)/32)*32);
                extra+=capacity[i];
            }
        }
        shared_ptr<GPU<GradientRow>> slab;
        if(extra) slab=make_shared<GPU<GradientRow>>(extra);
        size_t offset=0;
        for(int i=0;i<n;i++) {
            const auto& slot=groups[pending[begin+i]];
            jobs[i]={slot.rows,capacity[i]?slab->p+offset:slot.rows,slot.count};
            offset+=capacity[i];
        }
        upload(updates,jobs);
        upper=min(upper,g.nets.size()+g.arcs.size());
        if(initializing) {
            cu(cudaError_t(dsta_group_start(n,stride,table->p,updates->p,totals(g))));
        } else {
            reserve(prior,upper);
            if(delta) reserve(changes,upper);
            cu(cudaError_t(dsta_group_commit(n,stride,table->p,updates->p,totals(g),upper,
                                             delta?changes->p:nullptr,ctl+4)));
        }
        if(delta) {
            int size=read(ctl+4);
            vector<GroupDelta> rows(size);
            if(size) cu(cudaMemcpy(rows.data(),changes->p,size*sizeof(GroupDelta),cudaMemcpyDeviceToHost));
            for(auto& r:rows) {
                // Two chunks may contribute to the same global coordinate.
                auto [it,fresh]=delta->try_emplace(r.before.id,r);
                if(!fresh) it->second.after=r.after;
            }
        }
        for(int i=0;i<n;i++) {
            auto& slot=groups[pending[begin+i]];
            if(capacity[i]) {
                slot.owner=slab;slot.rows=jobs[i].new_rows;slot.capacity=capacity[i];
            }
            cached_rows=cached_rows-slot.count+sizes[i];
            slot.count=sizes[i];slot.dirty=false;
        }
    }

    // Preview each trial relative to the same nominal cache. Sparse results
    // remain on the device until exported, before the next batch chunk.
    struct Snapshot {const GradientRow* rows=nullptr;int count=0;};
    using Replacements=map<int,Snapshot>;
    Replacements preview(const Graph& g,const Pick* picks,const int* dst,const PullOverlay& overlay,
                         const vector<PullPhase>& views,vector<GroupJob>& jobs,Work& work) {
        if(jobs.empty()) return {};
        upload(phase_gpu,views);
        vector<int> ids;
        vector<size_t> sizes;
        for(auto& j:jobs) {
            if(ids.empty() || ids.back()!=j.trial) {
                ids.push_back(j.trial);
                sizes.push_back(0);
            }
            j.trial=int(ids.size())-1;
            sizes.back()+=max(64,groups[j.original].count);
        }
        int m=ids.size();
        vector<int> strides(m,256);
        for(int i=0;i<m;i++)
            while(size_t(strides[i])<2*sizes[i]) {
                require(strides[i]<INT_MAX/2,"Trial accumulator too large");
                strides[i]*=2;
            }
        auto* ctr=reserve(trial_counts,2*m).p;
        for(;;) {
            size_t size=accumulate(strides.begin(),strides.end(),size_t(0)),pos=0;
            auto* hash=reserve(buckets,size).p;
            auto* rows=reserve(trial_rows,size).p;
            vector<TrialTable> tables(m);
            for(int i=0;i<m;i++) {
                tables[i]={hash+pos,rows+pos,ctr+i,ctr+m+i,strides[i]};
                pos+=strides[i];
            }
            upload(targets,tables);
            cu(cudaMemset(hash,0,size*sizeof(TrialBucket)));
            cu(cudaMemset(ctr,0,2*m*sizeof(int)));
            for(int begin=0;begin<int(jobs.size());) {
                int n=min(chunk,int(jobs.size())-begin);
                while(!compute(g,picks,dst,overlay,jobs.data()+begin,n,work,nullptr)) n/=2;
                vector<GroupUpdate> old(n);
                for(int i=0;i<n;i++) {
                    auto& slot=groups[jobs[begin+i].original];
                    old[i]={slot.rows,nullptr,slot.count};
                }
                upload(updates,old);
                cu(cudaError_t(dsta_trial_merge(n,stride,table->p,updates->p,jobs_gpu->p,targets->p)));
                begin+=n;
            }
            GroupTotals t{result.loads->p,result.delays->p,high->p,low->p,support->p,nullptr,nullptr,
                          nullptr,nullptr,int(g.nets.size()),int(g.arcs.size())};
            cu(cudaError_t(dsta_trial_finish(m,*max_element(strides.begin(),strides.end()),targets->p,t)));
            vector<int> counts(2*m);
            cu(cudaMemcpy(counts.data(),ctr,counts.size()*sizeof(int),cudaMemcpyDeviceToHost));
            bool retry=false;
            for(int i=0;i<m;i++) if(counts[m+i]) {
                require(strides[i]<INT_MAX/2,"Trial accumulator too large");
                strides[i]*=2;
                retry=true;
            }
            if(retry) continue;
            Replacements out;
            for(int i=0;i<m;i++) out[ids[i]]={tables[i].rows,counts[i]};
            return out;
        }
    }

    py::dict indexed(py::dict& stats) {
        py::dict out;
        size_t words=0,rows=0;
        for(int axis=0;axis<2;axis++) {
            auto& values=axis?*result.delays:*result.loads;
            int n=values.n/2;
            auto* bits=active_ids->p+words;
            words+=(n+31)/32;
            reserve(offsets,(n+8191)/8192);
            cu(cudaError_t(dsta_group_offsets(n,bits,offsets->p,control->p)));
            int count=read(control->p);
            rows+=count;
            py::array_t<int> ids(count);
            py::array_t<double> setup(count),hold(count);
            if(count) {
                reserve(export_ids,count+count/8);
                reserve(export_values,2ULL*(count+count/8));
                cu(cudaError_t(dsta_group_pack(n,bits,offsets->p,values.p,count,export_ids->p,export_values->p)));
                cu(cudaMemcpy(ids.mutable_data(),export_ids->p,count*sizeof(int),cudaMemcpyDeviceToHost));
                cu(cudaMemcpy(setup.mutable_data(),export_values->p,count*sizeof(double),cudaMemcpyDeviceToHost));
                cu(cudaMemcpy(hold.mutable_data(),export_values->p+count,count*sizeof(double),cudaMemcpyDeviceToHost));
            }
            out[axis?"edge_ids":"net_ids"]=ids;
            out[axis?"setup_ddelay":"setup_dload"]=setup;
            out[axis?"hold_ddelay":"hold_dload"]=hold;
        }
        stats["downloaded_gradient_rows"]=rows;
        return out;
    }

    py::dict run(const Graph& g,const Schedule& s,const vector<PhaseTape>& phases,
                 const Pick* picks,bool screening,
                 const vector<int>& endpoints,const int* dst,py::dict& stats,bool delta,bool device_export) {
        auto start=Clock::now();
        bool cold=!ready;
        if(cold) reset(g,s,endpoints.size());
        else sort(pending.begin(),pending.end());
        endpoint_count=endpoints.size();
        base_views.resize(phases.size());
        for(size_t i=0;i<phases.size();i++) {
            auto& phase=phases[i];
            for(int h=0;h<2;h++) {
                auto& v=base_views[i].base[h];
                v=phase.device[h];
                v.clock_parent[0]=phase.clock->parents(s);
                v.clock_parent[1]=phase.opposite->parents(s);
            }
        }
        if(!pending.empty()) upload(phase_gpu,base_views);
        Work work;
        Deltas diff;
        // If a CUDA allocation or launch fails, the next evaluation must
        // rebuild the totals rather than reuse a partially committed cache.
        ready=false;
        initializing=cold;
        int step=chunk;
        if(cold && pending.size()>chunk) {
            size_t available,total;
            cu(cudaMemGetInfo(&available,&total));
            if(available>(768ULL<<20)) step=1024;
        }
        for(int begin=0;begin<int(pending.size());begin+=step)
            process(g,picks,dst,begin,min(begin+step,int(pending.size())),
                    work,delta?&diff:nullptr);
        if(cold) cu(cudaError_t(dsta_group_finalize(totals(g))));
        if(cold || !pending.empty()) cu(cudaStreamSynchronize(nullptr));
        stats["reverse_sweep_seconds"]=seconds(start);
        stats["tns_cache_initialized"]=cold;
        stats["incremental_reverse"]=!cold && work.visited<endpoints.size();
        stats["reverse_endpoint_pins"]=work.visited;
        stats["reverse_total_pins"]=endpoints.size();
        stats["gpu_updated_groups"]=pending.size();
        stats["gpu_total_groups"]=groups.size();
        stats["gpu_group_rows"]=cached_rows;
        stats["gpu_group_payload_bytes"]=cached_rows*sizeof(GradientRow);
        stats["gpu_path_terms"]=work.tasks;
        stats["gpu_local_partials"]=work.partials;
        stats["resident_seeds"]=work.seeds;
        stats["cuda_graph_captures"]=work.captures;
        stats["cuda_graph_replays"]=work.replays;
        stats["gpu_endpoint_selection"]=true;
        if(screening) {pending.clear();ready=true;return py::dict();}
        py::dict out;
        if(delta) {
            stats["downloaded_gradient_rows"]=diff.size();
            auto emit_axis=[&](bool load,auto emit) {
                for(auto& [id,r]:diff) {
                    if((id<int(g.nets.size()))!=load) continue;
                    if(r.before.setup!=r.after.setup || r.before.hold!=r.after.hold)
                        emit(load?id:id-int(g.nets.size()),r.after.setup,r.after.hold);
                }
            };
            out=sparse_export(g,[&](auto emit){emit_axis(true,emit);},[&](auto emit){emit_axis(false,emit);});
        } else if(g.cfg.indexed && !device_export) out=indexed(stats);
        else out=result.export_result(g,stats,false,false,device_export);
        pending.clear();
        ready=true;
        return out;
    }
};
