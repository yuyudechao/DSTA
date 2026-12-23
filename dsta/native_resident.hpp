// Session-owned GPU pullback. The host chooses active endpoint constraints
// from the cached scores. Timing, clock and electrical adjoints stay on GPU.
#pragma once
// Reserved buffer rows form a suffix within each nominal level. Splice
// just the active stages between the driver and its original receivers.
struct ReversePlan {
    struct Run { int first,count;bool added; };
    vector<Run> runs;
    unique_ptr<GPU<int>> extra;
    ReversePlan(const Graph& g,const Schedule& s,const vector<int>& levels,const vector<int>& ranks) {
        vector<int> reserved(levels.size()),slots;
        map<I,vector<int>> inserts;
        if(g.interleaved) {
            for(int pin=g.base_pins;pin<int(g.pins.size());++pin) reserved[ranks[pin]]+=2;
            for(int v=2*g.base_pins;v<2*g.base_pins+4*g.added;v++)
                inserts[s.rank(v/2,ranks)].push_back(s.slot[v]);
        }
        auto it=inserts.begin();
        for(int l=0;l+1<int(levels.size());l++) {
            int count=levels[l+1]-levels[l]-reserved[l];
            if(count) runs.push_back({levels[l],count,false});
            for(;it!=inserts.end() && int(it->first>>32)==l;++it) {
                runs.push_back({int(slots.size()),int(it->second.size()),true});
                slots.insert(slots.end(),it->second.begin(),it->second.end());
            }
        }
        if(!slots.empty()) extra=make_unique<GPU<int>>(slots);
    }
};
struct ResidentReverse {
    unique_ptr<GPU<double>> scratch,loads,delays;
    unique_ptr<GPU<ObjectiveSeed>> upload;
    unique_ptr<GPU<int>> count;
    unique_ptr<GPU<GradientRow>> rows;
    vector<GradientRow> previous[2];
    bool previous_delta=false;

    vector<GradientRow> compact(GPU<double>& values) {
        int n=values.n/2;
        if(!count) count=make_unique<GPU<int>>(1);
        if(!rows) rows=make_unique<GPU<GradientRow>>(min(65536,n));
        for(;;) {
            count->zero();
            cu(cudaError_t(dsta_gradient_rows(n,values.p,values.p+n,rows->n,count->p,rows->p)));
            int size=count->get()[0];
            if(size>int(rows->n)) {
                rows=make_unique<GPU<GradientRow>>(size);
                continue;
            }
            vector<GradientRow> data(size);
            if(size) cu(cudaMemcpy(data.data(),rows->p,size*sizeof(GradientRow),cudaMemcpyDeviceToHost));
            if(size<32768) sort(data.begin(),data.end(),[](auto a,auto b){return a.id<b.id;});
            else {
                // Atomic compaction produces an unordered permutation. Restore
                // stable ID order in linear time on large sparse exports.
                vector<GradientRow> tmp(size);
                constexpr int bits=12,radix=1<<bits;
                for(int shift=0;shift<31 && unsigned(n-1)>>shift;shift+=bits) {
                    int offsets[radix+1]{};
                    auto digit=[&](int i){return (i>>shift)&(radix-1);};
                    for(auto& r:data) ++offsets[digit(r.id)+1];
                    partial_sum(offsets,offsets+radix+1,offsets);
                    for(auto& r:data) tmp[offsets[digit(r.id)]++]=r;
                    data.swap(tmp);
                }
            }
            return data;
        }
    }
    template<class Emit>
    void export_rows(int axis,const vector<GradientRow>& current,bool delta,Emit emit) const {
        const auto& old=previous[axis];
        size_t i=0;
        for(auto r:current) {
            if(delta) {
                while(i<old.size() && old[i].id<r.id) emit(old[i++].id,0.,0.);
                if(i<old.size() && old[i].id==r.id) {
                    auto p=old[i++];
                    if(r.setup==p.setup && r.hold==p.hold) continue;
                }
            }
            emit(r.id,r.setup,r.hold);
        }
        if(delta) while(i<old.size()) emit(old[i++].id,0.,0.);
    }

    static ObjectiveSeed make_seed(const Graph& g,const vector<PhaseTape>& phases,const vector<int>& endpoints,
                                   const Choice& c,int j,int h) {
        const auto& p=phases.at(c.phase);
        ObjectiveSeed z{2*endpoints[j/2]+j%2,c.rank};
        z.weight=h?1.:-1.;
        switch(c.expression) {
        case PortData: z.rank=0;break;
        case PortReg: z.rank=-2;break;
        case PortInput: z.rank=-1;break;
        default: {
            const auto& check=g.checks[c.check];
            z.clock=check.ck^(c.expression==LatchOpen);
            z.side=!p.clock->reachable[z.clock];
            if(c.expression!=LatchOpen) z.table=check.tab;
            if(c.expression==CheckInput) {
                z.rank=-1;z.weight=-1.;
                break;
            }
            z.common=c.common;
            if(c.common!=-1 && !p.clock->reachable[check.ck]) {
                z.cross=c.common<0;
                if(z.cross) z.common=-2-c.common;
                auto& sample=(z.cross?p.opposite:p.clock)->time(z.common);
                double diff=sample.at[h]-sample.at[1-h];
                z.credit=(diff>0.)-(diff<0.);
            }
            break;
        }
        }
        return z;
    }

    py::dict run(const Graph& g,const Schedule& s,int K,const vector<PhaseTape>& phases,
                 const vector<Choice> (&choices)[2],const vector<double> (&slack)[2],
                 const vector<int>& endpoints,py::dict& stats,bool want_delta,bool delta,bool device_export,const ElectricOrder* electric) {
        auto start=Clock::now();
        const size_t n=2*g.pins.size(),size=n*(K+5);
        stats["resident_workspace_reused"]=bool(scratch && scratch->n>=size);
        if(!scratch || scratch->n<size) {
            scratch.reset();
            scratch=make_unique<GPU<double>>(size);
        }
        if(!loads) loads=make_unique<GPU<double>>(2*g.nets.size());
        if(!delays) delays=make_unique<GPU<double>>(2*g.arcs.size());
        loads->zero();delays->zero();
        double* adj=scratch->p;
        double* slew=adj+n*(K+2);
        ReversePlan timing(g,s,s.levels,g.level);
        unique_ptr<ReversePlan> electrical;
        if(electric) electrical=make_unique<ReversePlan>(g,s,electric->levels,electric->rank);
        size_t seeded=0;
        for(int h=0;h<2;h++) {
            vector<vector<ObjectiveSeed>> seeds(phases.size());
            auto include=[&](int j) {
                auto c=choices[h][j];
                if(c.expression!=Constant)
                    seeds[c.phase].push_back(make_seed(g,phases,endpoints,c,j,h));
            };
            int worst=-1;
            for(int i=0;i<int(endpoints.size());i++) {
                int j=2*i+(slack[h][2*i+1]<slack[h][2*i]);
                if(slack[h][j]>=0.) continue;
                if(g.cfg.objective=="tns") include(j);
                else if(worst<0 || slack[h][j]<slack[h][worst]) worst=j;
            }
            if(worst>=0) include(worst);
            for(size_t i=0;i<phases.size();i++) {
                auto& active=seeds[i];
                if(active.empty()) continue;
                seeded+=active.size();
                if(!upload || upload->n<active.size())
                    upload=make_unique<GPU<ObjectiveSeed>>(max(active.size(),endpoints.size()));
                cu(cudaMemcpy(upload->p,active.data(),active.size()*sizeof(ObjectiveSeed),cudaMemcpyHostToDevice));
                auto& p=phases[i];
                ReverseView views[]={p.device[h],p.device[1-h]};
                bool capture=any_of(active.begin(),active.end(),[](const auto& z){return z.clock>=0;});
                for(int pass=0;pass<=int(capture);++pass) {
                    cu(cudaMemset(adj,0,size*sizeof(double)));
                    auto& v=views[pass];
                    if(capture) {
                        v.clock_parent[0]=p.clock->parents(s);
                        v.clock_parent[1]=p.opposite->parents(s);
                        v.clock_adj[0]=slew+n;v.clock_adj[1]=slew+2*n;
                    }
                    cu(cudaError_t(dsta_objective_seed(active.size(),upload->p,views[0],views[1],pass,adj,slew)));
                    auto propagate=[&](const ReversePlan& plan,int stage) {
                        auto view=v;
                        for(auto it=plan.runs.rbegin();it!=plan.runs.rend();++it) {
                            auto& slots=stage==2?view.electric_slots:view.timing_slots;
                            slots=it->added?plan.extra->p:(stage==2?v.electric_slots:nullptr);
                            cu(cudaError_t(dsta_reverse_level(view,it->first,it->count,stage,adj,slew,
                                                  loads->p+h*g.nets.size(),delays->p+h*g.arcs.size())));
                        }
                    };
                    propagate(timing,electrical?1:0);
                    if(electrical) propagate(*electrical,2);
                }
            }
        }
        cu(cudaStreamSynchronize(nullptr));
        stats["reverse_sweep_seconds"]=seconds(start);
        stats["incremental_reverse"]=false;
        stats["reverse_endpoint_pins"]=endpoints.size();stats["reverse_total_pins"]=endpoints.size();
        stats["resident_seeds"]=seeded;
        stats["resident_workspace_bytes"]=(scratch->n+loads->n+delays->n)*sizeof(double);
        return export_result(g,stats,want_delta,delta,device_export);
    }

    py::dict export_result(const Graph& g,py::dict& stats,bool want_delta,bool delta,bool device_export,int added=-1) {
        if(device_export) {
            // Return owning CUDA snapshots. A later trial reuses the scratch
            // and accumulators without changing an optimizer's previous result.
            py::dict out;
            auto torch=py::module_::import("torch");
            int device=0;cu(cudaGetDevice(&device));
            auto copy=[&](const char* key,GPU<double>& values,size_t n) {
                auto tensor=torch.attr("empty")(py::make_tuple(2,n),py::arg("dtype")=torch.attr("float64"),
                                                py::arg("device")="cuda:"+to_string(device));
                auto ptr=reinterpret_cast<double*>(tensor.attr("data_ptr")().cast<uintptr_t>());
                auto stream=torch.attr("cuda").attr("current_stream")(device).attr("cuda_stream").cast<uintptr_t>();
                auto cuda_stream=reinterpret_cast<cudaStream_t>(stream);
                cu(cudaMemcpy2DAsync(ptr,n*sizeof(double),values.p,values.n/2*sizeof(double),n*sizeof(double),
                                     2,cudaMemcpyDeviceToDevice,cuda_stream));
                cu(cudaStreamSynchronize(cuda_stream));
                out[key]=tensor;
            };
            if(added<0) added=g.added;
            copy("dload",*loads,g.base_nets+added);
            copy("ddelay",*delays,g.base_arcs+4*added);
            stats["downloaded_gradient_rows"]=0;
            return out;
        }
        auto dc=compact(*loads),dd=compact(*delays);
        stats["downloaded_gradient_rows"]=dc.size()+dd.size();
        if(g.cfg.indexed && !delta) {
            py::dict result;
            auto pack=[&](const vector<GradientRow>& axis,bool load) {
                py::array_t<int> ids(axis.size());
                py::array_t<double> setup(axis.size()),hold(axis.size());
                auto* idx=ids.mutable_data();auto* a=setup.mutable_data();auto* b=hold.mutable_data();
                for(size_t i=0;i<axis.size();i++) {
                    idx[i]=axis[i].id;a[i]=axis[i].setup;b[i]=axis[i].hold;
                }
                result[load?"net_ids":"edge_ids"]=ids;
                result[load?"setup_dload":"setup_ddelay"]=setup;
                result[load?"hold_dload":"hold_ddelay"]=hold;
            };
            pack(dc,true);pack(dd,false);
            if(want_delta) {previous[0]=move(dc);previous[1]=move(dd);}
            return result;
        }
        auto result=sparse_export(g,[&](auto emit){export_rows(0,dc,delta,emit);},
                                    [&](auto emit){export_rows(1,dd,delta,emit);});
        if(want_delta) {previous[0]=move(dc);previous[1]=move(dd);}
        return result;
    }
};
