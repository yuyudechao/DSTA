// Fuse disjoint candidate cones into one packed schedule. Only boundary
// states and immutable clock paths are shared with the nominal GPU graph.
#pragma once
using BatchEdit=tuple<map<string,double>,map<int,double>,map<string,string>,
                      map<string,pair<int,int>>,py::list,vector<string>>;
struct BatchGraph {
    struct Range {
        int trial,first,last,nodes,delta,added;
        size_t start_patch,end_patch,start_cap,end_cap,start_load,end_load,arc_count,net_count;
        vector<int> roots;
    };
    GpuTnsCache::Replacements replacements;
    GpuTnsCache::Work work;
    map<int,int> groups;
    vector<Range> ranges;
    vector<EndpointRef> endpoints;
    vector<int> pins,dst,original,drivers,original_nets;
    vector<I> nodes,row{0};
    vector<CandidateArc> mapping;
    vector<CandidatePatch> patches;
    vector<int> patched_arcs;
    bool refresh=false;
    static CandidatePatch coefficients(const Graph& g,const Arc& a) {
        I tag=a.launch?INT64_MAX:g.pins[a.s/2].inst<0?-2:0;
        if(a.constant_mask || a.electrical_only) tag=INT64_MIN;
        auto scale=a.t<0?g.receiver_scale(a.s,a.d):make_pair(0.,0.);
        return {a.t,a.st,tag,{a.wire,a.early_wire,scale.first,scale.second}};
    }
    vector<CandidateNet> overrides;
    struct LoadInput {
        int trial,net;
        string name;
        array<double,4> base,far;
    };
    struct DelayInput {int trial,arc,local;};
    vector<LoadInput> loads;
    vector<DelayInput> shifts;
    vector<unsigned char> skip;
    map<I,vector<int>> timing,electric;

    void append(Prepared& p,int trial,const DirtyCone& cone,const Prepared::Preview& changes,
                const map<int,double>& delays,const map<string,double>& input,const BufferTrial& overlay) {
        auto& g=p.g;auto& s=p.s;
        size_t first_patch=patches.size(),first_cap=overrides.size(),first_load=loads.size();
        unordered_map<int,int> local,net_map;
        local.reserve(cone.slots.size());
        auto rf=[&](int v) {
            auto [it,fresh]=local.try_emplace(v/2,pins.size());
            if(fresh) pins.push_back(v/2);
            return it->second*2+v%2;
        };
        auto net=[&](int i) {
            auto [it,fresh]=net_map.try_emplace(i,original_nets.size());
            if(fresh) {
                original_nets.push_back(i);
                auto pos=changes.caps.find(i);
                if(pos!=changes.caps.end()) {
                    CandidateNet x{it->second,{}};
                    copy_n(pos->second.data(),20,x.caps);
                    overrides.push_back(x);
                }
            }
            return it->second;
        };
        for(int v:changes.roots) if(!(v%2)) drivers.push_back(rf(v)/2);
        // Translate contiguous source rows to local indices even when
        // electrical and timing levels use different orders. Boundary
        // wires keep their nominal samples and use the base pullback.
        unordered_map<int,int> wave_start;
        int start=dst.size();
        for(int k:cone.slots) {
            if(s.row[k+1]-s.row[k]>1) wave_start.emplace(s.nodes[2*k],start);
            start+=s.row[k+1]-s.row[k];
        }
        int first=endpoints.size();
        for(int k:cone.slots) {
            int v=s.nodes[2*k],dest=rf(v),slot=nodes.size()/2;
            int index=p.endpoints.score_index[v/2];
            if(index>=0) endpoints.push_back({index,dest/2});
            timing[s.rank(v/2,g.level)].push_back(slot);
            if(p.electrical.order) electric[s.rank(v/2,p.electrical.order->rank)].push_back(slot);
            nodes.insert(nodes.end(),{dest,0});
            for(int j=s.row[k];j<s.row[k+1];j++) {
                int e=s.order[j],id=dst.size();
                auto it=changes.arcs.find(e);
                const auto& a=it==changes.arcs.end()?g.arcs[e]:it->second;
                int patch=-1;
                if(it!=changes.arcs.end()) {
                    patch=patches.size();
                    patched_arcs.push_back(e);
                    patches.push_back(coefficients(g,a));
                }
                I range=-1;
                if(a.t<0 && s.wave_range(a)>0) {
                    range=-2; // retain the gathered sample if the source lies outside the cone
                    auto wave=wave_start.find(a.s);
                    if(wave!=wave_start.end()) {
                        int k=s.slot[a.s];
                        I begin=wave->second;
                        range=(begin<<32)|(begin+s.row[k+1]-s.row[k]);
                    }
                }
                mapping.push_back({rf(a.s),net(a.net),patch,range});
                dst.push_back(dest);original.push_back(j);
                skip.push_back(a.latch_data);
                if(delays.count(e) && delays.at(e)!=0.) shifts.push_back({trial,e,id});
            }
            row.push_back(dst.size());
        }
        for(auto& [name,delta]:input) if(delta!=0.) {
            int i=p.net_index.count(name)?p.net_index.at(name):overlay.named.at(name);
            LoadInput x{trial,net_map.count(i)?net_map.at(i):-1,name,changes.unshifted.at(i),{}};
            copy_n(changes.caps.at(i).data()+4,4,x.far.begin());
            loads.push_back(x);
        }
        auto begin=endpoints.begin()+first;
        sort(begin,endpoints.end(),[](auto a,auto b){return a.index<b.index;});
        endpoints.erase(unique(begin,endpoints.end(),[](auto a,auto b){return a.index==b.index;}),endpoints.end());
        ranges.push_back({trial,first,int(endpoints.size()),int(cone.slots.size()),g.added-g.removed,g.added,
                          first_patch,patches.size(),first_cap,overrides.size(),first_load,loads.size(),
                          changes.arcs.size(),changes.caps.size(),changes.roots});
    }

    // Compatible cell masters and positions can change RC and LUT entries
    // without changing the scheduled cone. A different set of roots or
    // patches invalidates the layout and requires rebuilding the batch.
    bool update_layout(const Graph& g,const Range& r,const Prepared::Preview& preview,
                       const NetNames& index,const BufferTrial& trial) {
        if(r.roots!=preview.roots || r.arc_count!=preview.arcs.size() || r.net_count!=preview.caps.size())
            return false;
        for(size_t j=r.start_patch;j<r.end_patch;j++) {
            auto it=preview.arcs.find(patched_arcs[j]);
            if(it==preview.arcs.end()) return false;
            patches[j]=coefficients(g,it->second);
        }
        for(size_t j=r.start_cap;j<r.end_cap;j++) {
            auto& net=overrides[j];
            auto it=preview.caps.find(original_nets[net.id]);
            if(it==preview.caps.end()) return false;
            copy_n(it->second.data(),20,net.caps);
        }
        for(size_t j=r.start_load;j<r.end_load;j++) {
            auto& x=loads[j];
            int i=index.count(x.name)?index.at(x.name):trial.named.at(x.name);
            x.base=preview.unshifted.at(i);
            copy_n(preview.caps.at(i).data()+4,4,x.far.begin());
        }
        refresh=true;
        return true;
    }

    struct ScheduleView {
        vector<BatchLevel> levels;
        unique_ptr<GPU<int>> slots;
        unique_ptr<GPU<I>> arcs,latch;
        ScheduleView(const BatchGraph& graph,bool electrical) {
            vector<int> ids;vector<I> edges,late;
            for(auto& [rank,group]:electrical?graph.electric:graph.timing) {
                int first=edges.size();
                for(int k:group) {
                    ids.push_back(k);
                    if(electrical || graph.electric.empty()) for(I j=graph.row[k];j<graph.row[k+1];j++)
                        (electrical && graph.skip[j]?late:edges).push_back(j);
                }
                levels.push_back({int(ids.size()-group.size()),int(group.size()),first,int(edges.size())-first});
            }
            slots=make_unique<GPU<int>>(ids);
            arcs=make_unique<GPU<I>>(edges);
            latch=make_unique<GPU<I>>(late);
        }
    };

    void score(Prepared& p,int phase_id,int K,int cols,BatchState state,double* slack) const {
        auto& pack=*p.packed[phase_id];auto& clock=*p.clocks[phase_id];auto& opp=*p.clocks[phase_id^1];
        const auto& dom=p.cfg.domains[phase_id/2];
        auto& cfg=p.cfg;auto& g=p.g;
        for(int h=0;h<2;h++) {
            vector<EndpointOp> ops,ports;
            vector<I> data,capture;
            bool cross=false;
            for(int i=0;i<int(endpoints.size());i++) {
                auto [index,pin]=endpoints[i];
                for(int k=p.scores.offsets[index];k<p.scores.offsets[index+1];k++) {
                    int j=p.scores.checks[k];auto& c=g.checks[j];
                    if(c.hold!=h || (!clock.reachable[c.ck] && !opp.reachable[c.ck])) continue;
                    auto op=check_op(g,dom,phase_id%2,clock,opp,p.endpoints,j,h);
                    op.pin=2*pin+c.pin%2;op.index=2*i+c.pin%2;
                    ops.push_back(op);data.push_back(op.pin);
                    I id=clock.id[c.ck];
                    if(!clock.reachable[c.ck] && opp.id[c.ck]) {id=-1-opp.id[c.ck];cross=true;}
                    capture.push_back(id);
                }
                auto& orig=g.pins[p.endpoints.pins[index]];
                if(dom.io && orig.inst<0) {
                    auto& port=g.ports[orig.type];
                    if(!contains(cfg.to,port.name)) for(int rf=0;rf<2;rf++)
                        ports.push_back(port_op(cfg,dom,phase_id%2,port,h,2*pin+rf,2*i+rf));
                }
            }
            ops.insert(ops.end(),ports.begin(),ports.end());
            if(ops.empty()) continue;
            GPU<EndpointOp> dops(ops);
            GPU<I> dp(data),cp(capture);
            GPU<double> chosen(data.size());
            auto& saved=*pack.saved;
            if(cross) ensure_cross_paths(pack,clock,opp);
            cu(cudaError_t(dsta_batch_choose(data.size(),K,clock.depth,h?1:cols,h?cols:1,!h,dp.p,cp.p,
                pack.paths->p,h?state.early_tags:state.tags,h?state.early:state.at,h?saved.late.p:saved.early.p,
                h?state.early_extra:state.extra,chosen.p,opp.depth,cross?pack.opposite_paths->p:nullptr,
                cross?pack.launch_spread->p:nullptr,cross?pack.capture_spread->p:nullptr,h?saved.early.p:saved.late.p)));
            CheckBank bank{p.xs.p,p.ys.p,p.zs.p,p.sizes.p,p.b.nx,p.b.ny,cols,cfg.unc[h],cfg.budgets[0],
                           cfg.budgets[1],cfg.budgets[2]};
            cu(cudaError_t(dsta_score(ops.size(),data.size(),h,dops.p,bank,chosen.p,h?state.early:state.at,
                                      h?state.early_slew:state.slew,slack+2*h*endpoints.size())));
        }
    }

    struct LocalTiming {
        GPU<double> la,ea,le,ee;
        GPU<I> arcs,lt,et;
        LocalTiming(size_t n,int cols,int K,size_t size):
            la(n*cols),ea(n),le(n*(K-1)),ee(n*(K-1)),arcs(size),lt(n*K),et(n*K) {}
    };
    // Static scheduling, connectivity, electrical coefficients and all
    // candidate workspaces survive value-only changes. The nominal GPU
    // graph supplies every unedited coefficient, including phase tags.
    struct Resident {
        GPU<double> cap,w,shift,ls,es;
        GPU<I> nd,r;
        GPU<int> parent,ids,dest,orig,roots,net_ids,local;
        GPU<rcmodel::Drive> lw,ew;
        GPU<ArcSample> samples;
        GPU<unsigned char> changed,mask;
        GPU<CandidateArc> mapping;
        GPU<CandidatePatch> patches;
        GPU<CandidateNet> overrides;
        ScheduleView times,slews;
        vector<unique_ptr<LocalTiming>> timing_data;
        GpuSelection selection;
        unique_ptr<GPU<DeviceUpdate>> parameters;
        Resident(Prepared& p,const BatchGraph& b,int K,bool grad,size_t n,int cols):
            cap(20*b.original_nets.size()),w(4*b.dst.size()),shift(b.dst.size()),ls(n),es(n),
            nd(b.nodes),r(b.row),parent(grad?2*n:0),ids(b.pins),dest(b.dst),orig(b.original),roots(b.drivers),
            net_ids(b.original_nets),local(grad?n:0),lw(n),ew(n),samples(2*b.dst.size()),changed(2*n),
            mask(b.skip),mapping(b.mapping),patches(b.patches.size()),overrides(b.overrides.size()),
            times(b,false),slews(b,true) {
            shift.zero();
            if(grad) {
                vector<int> slots(n,-1);
                for(int i=0;i<int(b.nodes.size())/2;i++) slots[b.nodes[2*i]]=i;
                local.put(slots);
            }
            for(auto& pack:p.packed) if(pack) {
                timing_data.emplace_back(make_unique<LocalTiming>(n,cols,K,6*b.dst.size()));
            }
        }
        void assemble(Prepared& p,const BatchGraph& b) {
            patches.put(b.patches);overrides.put(b.overrides);
            cu(cudaError_t(dsta_candidate_caps(net_ids.n,p.g.nets.size(),net_ids.p,p.cap.p,
                                               overrides.n,overrides.p,cap.p)));
            size_t phase=0;
            for(auto& pack:p.packed) if(pack) {
                cu(cudaError_t(dsta_candidate_arcs(orig.n,orig.p,mapping.p,patches.p,pack->edges.p,
                    pack->wire.p,timing_data[phase]->arcs.p,phase==0?w.p:nullptr)));
                ++phase;
            }
        }
    };
    unique_ptr<Resident> resident;
    void update_inputs(const vector<BatchEdit>& edits) {
        vector<DeviceUpdate> updates;
        auto& d=*resident;
        auto write=[&](double* target) {
            if(updates.empty()) return;
            GpuTnsCache::upload(d.parameters,updates);
            cu(cudaError_t(dsta_update_values(updates.size(),d.parameters->p,target)));
            updates.clear();
        };
        for(auto& x:loads) {
            double add=get<0>(edits[x.trial]).at(x.name);
            for(int h=0;h<4;h++) {
                double value=x.base[h]+add;
                require(isfinite(value) && value>=x.far[h],"Negative near-end capacitance or invalid load on "+x.name);
                if(x.net>=0) updates.push_back({I(h*original_nets.size()+x.net),value});
            }
        }
        write(d.cap.p);
        for(auto x:shifts) updates.push_back({x.local,get<1>(edits[x.trial]).at(x.arc)});
        write(d.shift.p);
    }
    vector<double> run(Prepared& p,int K,bool gradients,const vector<BatchEdit>& edits) {
        work={};groups.clear();replacements.clear();
        if(endpoints.empty()) return {};
        size_t n=2*pins.size(),nets=original_nets.size();
        int cols=p.cfg.budget?3:1;
        if(!resident || refresh) {
            if(!resident) resident=make_unique<Resident>(p,*this,K,gradients,n,cols);
            resident->assemble(p,*this);
            refresh=false;
        }
        update_inputs(edits);
        auto& [cap,w,shift,ls,es,nd,r,parent,ids,dest,orig,roots,net_ids,local,lw,ew,samples,changed,
               mask,arc_map,arc_data,net_data,times,slews,timing_data,selection,parameters]=*resident;
        if(gradients) cu(cudaMemset(parent.p,0xff,parent.n*sizeof(int)));
        vector<PullPhase> views;
        if(gradients) {
            selection.begin(endpoints.size(),endpoints.size());
            views=p.gpu_tns.base_views;
        }
        changed.zero();
        cu(cudaError_t(dsta_mark_drivers(roots.n,roots.p,changed.p)));
        cu(cudaError_t(dsta_batch_samples(orig.n,orig.p,p.electrical.samples->p,samples.p)));
        GPU<double> slack(vector<double>(gradients?0:4*endpoints.size(),INFINITY));
        int ti=0;
        auto& ec=p.electrical;
        for(int phase=0;phase<int(p.packed.size());phase++) {
            if(!p.packed[phase]) continue;
            auto& [la,ea,le,ee,arcs,lt,et]=*timing_data[ti];
            BatchState state{la.p,ea.p,le.p,ee.p,ls.p,es.p,lt.p,et.p,lw.p,ew.p};
            auto& a=*p.packed[phase]->saved;
            BatchState source{a.late.p,a.early.p,a.le.p,a.ee.p,ec.sl[0]->p,ec.sl[1]->p,
                              a.lt.p,a.et.p,ec.wave[0]->p,ec.wave[1]->p};
            if(phase) source.wave=nullptr;
            cu(cudaError_t(dsta_batch_gather(n,K,cols,ids.p,state,source)));
            bool graph=gradients && p.cfg.cuda_graph && (K==1 || K==2 || K==4 || K==8 || K==16);
            int budget=6+int(p.cfg.budget)+(!phase && electric.empty()?0:8);
            ElectricView ev{arcs.p,w.p,p.xs.p,p.ys.p,p.zs.p,p.sizes.p,cap.p,nd.p,r.p,dest.p,ls.p,es.p,
                lw.p,ew.p,samples.p,parent.p,mask.p,p.b.nx,p.b.ny,int(nets),changed.p};
            if(!phase && !electric.empty()) {
                if(graph) p.gpu_tns.forward({ev,state,shift.p,nullptr,slews.slots->p,slews.arcs->p,4},
                                             slews.levels,0,work);
                else for(auto x:slews.levels) cu(cudaError_t(dsta_electric_level(ev,x.count,slews.slots->p+x.start,
                    x.edges,x.edges?slews.arcs->p+x.first:nullptr)));
                if(slews.latch->n) cu(cudaError_t(dsta_electric_level(ev,0,nullptr,slews.latch->n,slews.latch->p)));
            }
            if(graph) p.gpu_tns.forward({ev,state,shift.p,nullptr,times.slots->p,times.arcs->p,budget},
                                         times.levels,K,work);
            else for(auto x:times.levels) cu(cudaError_t(dsta_forward_rc(x.count,p.b.nx,p.b.ny,
                    budget,nets,K,nd.p,r.p,arcs.p,w.p,p.xs.p,p.ys.p,
                    p.zs.p,p.sizes.p,cap.p,nullptr,shift.p,nullptr,la.p,ea.p,ls.p,es.p,lt.p,et.p,nullptr,nullptr,
                    le.p,ee.p,lw.p,ew.p,samples.p,0,x.edges,dest.p,times.slots->p+x.start,
                    x.edges?times.arcs->p+x.first:nullptr,true,parent.p,nullptr,changed.p,nullptr)));
            if(gradients) {
                auto& v=views.at(ti);
                for(int h=0;h<2;h++) v.local[h]={nd.p,r.p,arcs.p,p.sizes.p,h?et.p:lt.p,w.p,
                    p.xs.p,p.ys.p,p.zs.p,cap.p,shift.p,h?ea.p:la.p,h?ee.p:le.p,h?es.p:ls.p,
                    samples.p,parent.p,K,h?1:cols,int(nets),p.b.nx,p.b.ny,h,nullptr,nullptr,nullptr,nullptr,0,nullptr};
                gpu_select_phase(p.g,p.cfg.domains[phase/2],phase%2,ti,*p.packed[phase],*p.clocks[phase],
                                 *p.clocks[phase^1],p.endpoints,endpoints,true,v.local,v.base,selection);
            } else score(p,phase,K,cols,state,slack.p);
            ++ti;
        }
        if(!gradients) return slack.get();

        auto values=selection.finish();
        vector<GroupJob> jobs;
        for(auto& range:ranges) {
            int last=-1;
            for(int i=range.first;i<range.last;i++) {
                int id=endpoints[i].index,group=id/GpuTnsCache::width;
                if(group!=last) {
                    jobs.push_back(GpuTnsCache::job(group,range.trial));
                    ++groups[range.trial];
                    last=group;
                }
                jobs.back().local[id%GpuTnsCache::width]=i;
            }
        }
        PullOverlay overlay{local.p,ids.p,orig.p,net_ids.p,dest.p,selection.chosen->p,int(dst.size())};
        replacements=p.gpu_tns.preview(p.g,p.scores.selection.chosen->p,p.dst.p,overlay,views,jobs,work);
        return values;
    }

    py::dict summarize(const Prepared& p,const Range& group,const vector<double>& slack,bool diagnostics) const {
        py::dict result,timing,named;
        auto& cache=p.scores;
        double wns[2]{},tns[2]{};
        int rf[2]{},pins=0,j=group.first;
        // Reuse the prefix up to the first dirty block. Replay any changed
        // suffix in nominal endpoint order to preserve FP64 TNS rounding.
        for(int b=0;b<int(cache.blocks.size());b++) {
            auto& block=cache.blocks[b];
            int begin=b*EndpointCache::width,end=min(begin+EndpointCache::width,int(p.endpoints.pins.size()));
            if(!diagnostics && (j==group.last || endpoints[j].index>=end)) {
                pins+=block.pins;
                for(int h=0;h<2;h++) {
                    rf[h]+=block.rf[h];wns[h]=min(wns[h],block.wns[h]);
                    if(!b || tns[h]==cache.blocks[b-1].prefix[h]) tns[h]=block.prefix[h];
                    else for(int i=begin;i<end;i++) tns[h]+=cache.worst[h][i];
                }
                continue;
            }
            for(int i=begin;i<end;i++) {
                bool changed=j<group.last && endpoints[j].index==i;
                int valid=0;
                const double* x[2];
                for(int h=0;h<2;h++) {
                    x[h]=changed?slack.data()+2*(h*endpoints.size()+j):cache.slack[h].data()+2*i;
                    double worst=min({0.,x[h][0],x[h][1]});
                    wns[h]=min(wns[h],worst);tns[h]+=worst;
                    int count=isfinite(x[h][0])+isfinite(x[h][1]);
                    valid+=count;rf[h]+=count;
                }
                if(diagnostics) named[py::str(p.g.name(p.endpoints.pins[i]))]=
                    py::make_tuple(x[0][0],x[0][1],x[1][0],x[1][1]);
                pins+=valid>0;j+=changed;
            }
        }
        for(int h=0;h<2;h++) {
            py::dict metrics;
            metrics["wns_ps"]=wns[h];metrics["tns_ps"]=tns[h];metrics["endpoint_edges"]=rf[h];
            timing[h?"hold":"setup"]=metrics;
        }
        if(diagnostics) result["endpoint_slack_ps"]=named;
        result["timing"]=timing;result["endpoint_pins"]=pins;
        result["pins"]=p.g.base_pins+2*group.delta;
        result["nets"]=p.g.base_nets+group.delta;
        result["rf_arcs"]=p.g.base_arcs+4*group.delta;
        result["rf_arc_id_limit"]=p.g.base_arcs+4*group.added;
        result["scheduled_rf_pins"]=group.nodes;
        result["evaluated_endpoint_pins"]=group.last-group.first;
        result["batch_path"]="fused";
        result["batch_trials"]=ranges.size();
        return result;
    }
};

// Retain one bounded, validated batch. Never keep Python dict references:
// callers may modify the same dictionaries between submissions.
struct CandidateCache {
    struct Key {
        vector<pair<string,bool>> loads;
        vector<pair<int,bool>> delays;
        map<string,string> resizes;
        map<string,pair<int,int>> moves;
        vector<BufferSpec> inserts;
        vector<string> deletes;
        explicit Key(const BatchEdit& edit) {
            for(auto& [id,x]:get<0>(edit)) {
                require(isfinite(x),"Invalid driver net or load "+id);
                loads.emplace_back(id,x!=0.);
            }
            for(auto [id,x]:get<1>(edit)) {
                require(isfinite(x),"Invalid native arc shift");
                delays.emplace_back(id,x!=0.);
            }
            resizes=get<2>(edit);moves=get<3>(edit);deletes=get<5>(edit);
            for(auto obj:get<4>(edit)) inserts.emplace_back(py::cast<py::dict>(obj));
        }
        bool operator==(const Key& b) const {
            return tie(loads,delays,resizes,moves,inserts,deletes)==
                   tie(b.loads,b.delays,b.resizes,b.moves,b.inserts,b.deletes);
        }
    };
    vector<Key> keys;
    vector<pair<int,string>> fallback;
    int width,limit;
    vector<unique_ptr<BatchGraph>> graphs;
    CandidateCache(const vector<BatchEdit>& edits,int k,int n):width(k),limit(n) {
        for(auto& edit:edits) keys.emplace_back(edit);
    }
    bool reuse(Prepared& p,const CandidateCache& next,const vector<BatchEdit>& edits) {
        if(width!=next.width || limit!=next.limit || keys.size()!=next.keys.size()) return false;
        // Scalar rows are re-evaluated on every submission. A structural
        // change may make one fusible, so reclassify the entire batch.
        for(auto& [i,reason]:fallback)
            if(!(keys[i]==next.keys[i]) || !keys[i].loads.empty() || !keys[i].delays.empty())
                return false;
        auto same_targets=[](const auto& a,const auto& b) {
            return a.size()==b.size() && equal(a.begin(),a.end(),b.begin(),
                                              [](auto& x,auto& y){return x.first==y.first;});
        };
        for(auto& graph:graphs) for(auto& r:graph->ranges) {
            int i=r.trial;
            auto& a=keys[i];auto& b=next.keys[i];
            if(a==b) continue;
            if(a.loads!=b.loads || a.delays!=b.delays || a.deletes!=b.deletes ||
               !same_targets(a.resizes,b.resizes) || !same_targets(a.moves,b.moves) ||
               a.inserts.size()!=b.inserts.size()) return false;
            for(size_t j=0;j<a.inserts.size();j++) {
                auto& x=a.inserts[j];auto& y=b.inserts[j];
                if(tie(x.instance,x.net,x.new_net,x.sinks)!=tie(y.instance,y.net,y.new_net,y.sinks)) return false;
            }
            BufferTrial trial;
            trial.specs=b.inserts;trial.deletions=b.deletes;
            bool ok;
            try {
                trial.apply(p.g,p.net_index,p.clocks);
                Prepared::Preview preview;
                p.patch(get<0>(edits[i]),get<1>(edits[i]),b.resizes,b.moves,false,trial,true,&preview);
                ok=!trial.clock_edit && graph->update_layout(p.g,r,preview,p.net_index,trial);
            } catch(...) {trial.exchange(p.g);throw;}
            trial.exchange(p.g);
            if(!ok) return false;
        }
        return true;
    }
};

// Sparse trial results are independent snapshots. A delta always refers to
// the prepared DEF, never to the preceding candidate or scalar delta chain.
struct BatchExport {
    Prepared& p;
    string format;
    py::dict nominal;
    explicit BatchExport(Prepared& p,string format):p(p),format(move(format)) {}
    void prepare() {
        py::dict stats;
        nominal=p.gpu_tns.indexed(stats);
    }
    struct Column {
        const int* id;
        const double *setup,*hold;
        int size;
        Column(const py::dict& data,bool net) {
            auto ids=data[net?"net_ids":"edge_ids"].cast<py::array_t<int>>();
            id=ids.data();size=ids.size();
            setup=data[net?"setup_dload":"setup_ddelay"].cast<py::array_t<double>>().data();
            hold=data[net?"hold_dload":"hold_ddelay"].cast<py::array_t<double>>().data();
        }
    };
    // Allocate Python objects under the GIL. Workers populate disjoint
    // snapshot buffers while nominal and the result dictionaries own them.
    struct Copy {
        Column base;
        vector<GradientRow> changes;
        vector<int> positions;
        int *keys;
        double *setup,*hold;
        void run() const {
            int cursor=0,src=0;
            auto copy_run=[&](int stop) {
                if(stop<=src) return;
                copy_n(base.id+src,stop-src,keys+cursor);
                copy_n(base.setup+src,stop-src,setup+cursor);
                copy_n(base.hold+src,stop-src,hold+cursor);
                cursor+=stop-src;src=stop;
            };
            for(size_t j=0;j<changes.size();j++) {
                auto r=changes[j];
                copy_run(positions[j]);
                if(src<base.size && base.id[src]==r.id) ++src;
                if(!r.setup && !r.hold) continue;
                keys[cursor]=r.id;setup[cursor]=r.setup;hold[cursor++]=r.hold;
            }
            copy_run(base.size);
        }
    };
    vector<Copy> pending;
    void flush() {
        if(pending.empty()) return;
        size_t total=0;
        for(auto& copy:pending) total+=copy.base.size;
        #pragma omp parallel for schedule(static) if(total>=65536 && pending.size()>1)
        for(int i=0;i<int(pending.size());i++) pending[i].run();
        pending.clear();
    }
    py::dict sparse(const vector<GradientRow>& rows) {
        py::dict out;
        int split=p.g.nets.size();
        auto middle=lower_bound(rows.begin(),rows.end(),split,[](auto r,int i){return r.id<i;});
        for(bool net:{true,false}) {
            int offset=net?0:split;
            auto first=net?rows.begin():middle,last=net?middle:rows.end();
            int n=last-first;
            if(format!="delta") {
                pending.push_back({Column(nominal,net),vector<GradientRow>(first,last),{},nullptr,nullptr,nullptr});
                auto& job=pending.back();
                auto& base=job.base;
                n=base.size;
                job.positions.reserve(last-first);
                int i=0;
                for(auto& r:job.changes) {
                    r.id-=offset;
                    if(i<base.size) i=lower_bound(base.id+i,base.id+base.size,r.id)-base.id;
                    job.positions.push_back(i);
                    n+=int(r.setup || r.hold)-int(i<base.size && base.id[i]==r.id);
                }
            }
            py::array_t<int> ids(n);
            py::array_t<double> setup(n),hold(n);
            auto* keys=ids.mutable_data();
            auto* a=setup.mutable_data();auto* b=hold.mutable_data();
            if(format=="delta") {
                for(int i=0;i<n;i++) {
                    keys[i]=first[i].id-offset;a[i]=first[i].setup;b[i]=first[i].hold;
                }
            } else {
                auto& job=pending.back();
                job.keys=keys;job.setup=a;job.hold=b;
            }
            out[net?"net_ids":"edge_ids"]=ids;
            out[net?"setup_dload":"setup_ddelay"]=setup;
            out[net?"hold_dload":"hold_ddelay"]=hold;
        }
        return out;
    }
    py::dict fallback_delta(const py::dict& current) {
        vector<GradientRow> rows;
        for(bool net:{true,false}) {
            Column a(nominal,net),b(current,net);
            int i=0,j=0;
            while(i<a.size || j<b.size) {
                int x=i<a.size?a.id[i]:INT_MAX,y=j<b.size?b.id[j]:INT_MAX;
                if(x!=y || a.setup[i]!=b.setup[j] || a.hold[i]!=b.hold[j])
                    rows.push_back({min(x,y)+(net?0:int(p.g.nets.size())),x<y?0.:b.setup[j],x<y?0.:b.hold[j]});
                i+=x<=y;j+=y<=x;
            }
        }
        return sparse(rows);
    }
    unique_ptr<GPU<SparseSource>> sources;
    unique_ptr<GPU<int>> counts;
    unique_ptr<GPU<double>> base_loads,base_delays;
    unique_ptr<GPU<GradientRow>> diff;
    GroupTotals base{};
    void save_base() {
        base=p.gpu_tns.totals(p.g);
        auto clone=[](double* src,size_t n) {
            auto copy=make_unique<GPU<double>>(n);
            if(n) cu(cudaMemcpy(copy->p,src,n*sizeof(double),cudaMemcpyDeviceToDevice));
            return copy;
        };
        base_loads=clone(base.loads,2ULL*base.nets);base.loads=base_loads->p;
        base_delays=clone(base.delays,2ULL*base.arcs);base.delays=base_delays->p;
    }
    void pack(const vector<SparseSource>& jobs,GroupTotals nominal,py::list chunks) {
        size_t n=0;
        for(auto& x:jobs) n+=x.count;
        if(!n) return;
        require(n<INT_MAX,"Too many sparse coordinates in a batch");
        auto torch=py::module_::import("torch");
        auto empty=[&](auto shape,const char* type) {
            return torch.attr("empty")(shape,py::arg("dtype")=torch.attr(type),
                                       py::arg("device")="cuda:"+to_string(p.device));
        };
        auto ids=empty(py::make_tuple(2,n),"int64");
        auto values=empty(py::make_tuple(2,n,2),"float64");
        // Respect the allocator's stream before writing on the native stream.
        auto stream=torch.attr("cuda").attr("current_stream")(p.device).attr("cuda_stream").cast<uintptr_t>();
        if(stream) cu(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)));
        auto* keys=reinterpret_cast<I*>(ids.attr("data_ptr")().cast<uintptr_t>());
        auto* data=reinterpret_cast<double*>(values.attr("data_ptr")().cast<uintptr_t>());
        GpuTnsCache::upload(sources,jobs);
        GpuTnsCache::reserve(counts,2).zero();
        SparseOutput out{keys,keys+n,data,data+2*n,counts->p,int(n)};
        cu(cudaError_t(dsta_sparse_pack(jobs.size(),sources->p,nominal,out)));
        int split=GpuTnsCache::read(counts->p);
        chunks.append(py::make_tuple(ids,values,split));
    }
    void pack_fallback(int trial,py::dict& row,py::list chunks) {
        auto t=p.gpu_tns.totals(p.g);
        GpuTnsCache::reserve(diff,8192);
        for(;;) {
            GpuTnsCache::reserve(counts,2).zero();
            cu(cudaError_t(dsta_sparse_diff(base,t,diff->n,diff->p,counts->p)));
            int n=GpuTnsCache::read(counts->p);
            if(size_t(n)>diff->n) {GpuTnsCache::reserve(diff,n);continue;}
            pack({{diff->p,n,trial}},base,chunks);
            row.attr("pop")("gradients");
            row["changed_gradient_rows"]=n;
            row["gradient_base"]="nominal";
            row["downloaded_gradient_rows"]=0;
            break;
        }
    }
    void write(py::dict& row,int added,GpuTnsCache::Snapshot changes) {
        row["changed_gradient_rows"]=changes.count;
        if(format=="device_delta") {
            row["gradient_base"]="nominal";row["downloaded_gradient_rows"]=0;
            return;
        }
        if(format!="device") {
            vector<GradientRow> merged(changes.count);
            if(changes.count) {
                cu(cudaMemcpy(merged.data(),changes.rows,changes.count*sizeof(GradientRow),cudaMemcpyDeviceToHost));
                sort(merged.begin(),merged.end(),[](auto a,auto b){return a.id<b.id;});
            }
            row["gradients"]=sparse(merged);
            if(format=="delta") row["gradient_base"]="nominal";
            return;
        }
        py::dict stats;
        auto out=p.gpu_tns.result.export_result(p.g,stats,false,false,true,added);
        if(changes.count) {
            auto ptr=[&](const char* k){return reinterpret_cast<double*>(out[k].attr("data_ptr")().cast<uintptr_t>());};
            cu(cudaError_t(dsta_trial_scatter(changes.count,changes.rows,p.g.nets.size(),p.g.base_nets+added,
                                              p.g.base_arcs+4*added,ptr("dload"),ptr("ddelay"))));
            cu(cudaStreamSynchronize(nullptr));
        }
        row["gradients"]=out;
    }
};

vector<py::dict> evaluate_batch(Prepared& p,int K,const vector<BatchEdit>& edits,int limit,bool diagnostics,
                                const string& objective,const string& format,py::list chunks) {
    bool gradients=objective=="tns";
    require(K>=0 && (objective.empty() || gradients),"Batch gradients require objective='tns'");
    require(format=="indexed" || (gradients && (format=="delta" || format=="device" || format=="device_delta")),"Invalid batch gradient_format");
    require(limit>0,"Invalid batch size");
    vector<py::dict> results(edits.size());
    if(edits.empty()) return results;
    cu(cudaSetDevice(p.device));omp_set_num_threads(p.workers);
    profile={};p.session=true;p.diagnostics=false;
    p.cfg.objective=objective;p.cfg.reverse=gradients?"gpu_incremental":"auto";
    p.cfg.indexed=true;p.want_delta=false;p.device_export=format=="device";
    K=p.validate_width(K);
    auto scalar=[&](const BatchEdit& edit) {
        const auto& [loads,delays,resizes,placements,inserts,deletes]=edit;
        p.edit(loads,delays,resizes,placements,false,inserts,deletes);
        if(p.packed.empty() || !p.packed.front() || !p.packed.front()->saved || p.packed.front()->saved->width!=K)
            p.cone.sparse=false;
        return p.evaluate(K,"",0.);
    };
    auto restore=[&]() {
        p.screening=gradients;
        try {scalar(BatchEdit{});}
        catch(...) {p.screening=false;throw;}
        p.screening=false;
    };
    auto key=make_shared<CandidateCache>(edits,K,limit);
    bool hit=false;
    if(gradients && p.candidate_cache) {
        try {hit=p.candidate_cache->reuse(p,*key,edits);}
        catch(...) {p.candidate_cache.reset();throw;}
    }
    if(!hit) {
        p.candidate_cache.reset();
        restore();
    }
    BatchExport output(p,format);
    if(gradients && format=="indexed") output.prepare();
    auto& g=p.g;
    auto run=[&](BatchGraph& batch) {
        bool assembled=!batch.resident || batch.refresh;
        auto slack=batch.run(p,K,gradients,edits);
        vector<SparseSource> jobs;
        for(auto& group:batch.ranges) {
            auto row=batch.summarize(p,group,slack,diagnostics);
            if(gradients) {
                output.write(row,group.added,batch.replacements[group.trial]);
                auto x=batch.replacements[group.trial];
                if(format=="device_delta") jobs.push_back({x.rows,x.count,group.trial});
                row["gpu_endpoint_selection"]=true;
                row["gpu_updated_groups"]=batch.groups[group.trial];
                row["gpu_total_groups"]=p.gpu_tns.groups.size();
                row["incremental_reverse"]=batch.groups[group.trial]<int(p.gpu_tns.groups.size());
                // Charge shared launches to the first row of this chunk only.
                bool first=&group==&batch.ranges.front();
                row["cuda_graph_captures"]=first?batch.work.captures:0;
                row["cuda_graph_replays"]=first?batch.work.replays:0;
            }
            row["candidate_cache_hit"]=hit;
            row["candidate_assembled"]=assembled && !batch.endpoints.empty();
            results[group.trial]=row;
        }
        if(!jobs.empty()) output.pack(jobs,p.gpu_tns.totals(g),chunks);
        output.flush();
    };
    vector<pair<int,string>> fallback;
    if(hit) {
        try {
            for(auto& batch:p.candidate_cache->graphs) run(*batch);
            p.candidate_cache->keys.swap(key->keys);
        } catch(...) {p.candidate_cache.reset();throw;}
        fallback=p.candidate_cache->fallback;
    }
    size_t retained=0;
    bool keep=gradients && !hit;
    DirtyCone dirty;
    size_t free=0,total=0;
    if(!hit) cu(cudaMemGetInfo(&free,&total));
    size_t budget=free/2;
    for(int i=0;!hit && i<int(edits.size());) {
        auto owner=make_unique<BatchGraph>();
        auto& batch=*owner;
        size_t bytes=0;
        for(int count=0;count<min(limit,65535) && i<int(edits.size());++count) {
            auto& [loads,delays,resizes,placements,inserts,deletes]=edits[i];
            if(!loads.empty() || !inserts.empty()) p.net_index.build(g);
            BufferTrial trial;
            trial.deletions=deletes;
            trial.specs=key->keys[i].inserts;
            try {
                trial.apply(g,p.net_index,p.clocks);
                Prepared::Preview preview;
                p.patch(loads,delays,resizes,placements,false,trial,true,&preview);
                dirty.build(g,p.s,preview.roots,true,false);
                bool clock=trial.clock_edit;
                if(dirty.sparse) for(auto& c:p.clocks)
                    if(any_of(dirty.slots.begin(),dirty.slots.end(),[&](int k){return c->reachable[p.s.nodes[2*k]];}))
                        {clock=true;break;}
                size_t edges=0;
                for(int k:dirty.slots) edges+=p.s.row[k+1]-p.s.row[k];
                size_t estimate=(dirty.slots.size()+edges)*(768+64ULL*K);
                if(gradients && dirty.sparse && !clock) {
                    estimate+=(dirty.slots.size()+edges)*(192+64ULL*K)*p.gpu_tns.base_views.size();
                    // A small data cone can still touch many costly groups.
                    // Include both the trial hash and compact output in the budget.
                    unordered_set<int> affected;
                    size_t rows=0;
                    for(int k:dirty.slots) {
                        int id=p.endpoints.score_index[p.s.nodes[2*k]/2];
                        if(id<0) continue;
                        int group=id/GpuTnsCache::width;
                        if(affected.insert(group).second) rows+=max(64,p.gpu_tns.groups[group].count);
                    }
                    estimate+=4*rows*(sizeof(TrialBucket)+sizeof(GradientRow));
                }
                if(!dirty.sparse || clock || estimate>budget)
                    fallback.emplace_back(i,clock?"clock":dirty.sparse?"memory":"wide");
                else if(bytes+estimate>budget) {
                    trial.exchange(g);
                    break;
                } else {
                    batch.append(p,i,dirty,preview,delays,loads,trial);
                    bytes+=estimate;
                }
            } catch(...) {trial.exchange(g);throw;}
            trial.exchange(g);
            ++i;
        }
        run(batch);
        retained+=bytes;
        if(keep && retained<=min(budget/2,size_t(512)<<20)) {
            if(!batch.ranges.empty()) key->graphs.push_back(move(owner));
        } else {keep=false;key->graphs.clear();}
    }
    // Clock ancestry and large cones require the regular session evaluation.
    // All user inputs were validated before changing the nominal GPU state.
    if(!fallback.empty()) {
        if(format=="delta") output.prepare();
        if(format=="device_delta") output.save_base();
        try {
            for(auto& [i,reason]:fallback) {
                p.screening=format=="device_delta";
                auto result=scalar(edits[i]);
                p.screening=false;
                if(format=="device_delta") output.pack_fallback(i,result,chunks);
                result["candidate_cache_hit"]=false;result["candidate_assembled"]=false;
                if(format=="delta") {
                    result["gradients"]=output.fallback_delta(result["gradients"].cast<py::dict>());
                    result["gradient_base"]="nominal";
                }
                result["batch_path"]=reason;result["batch_trials"]=1;
                if(diagnostics) {
                    py::dict named;
                    auto& x=p.scores.slack;
                    for(size_t j=0;j<p.endpoints.pins.size();j++)
                        named[py::str(g.name(p.endpoints.pins[j]))]=py::make_tuple(
                            x[0][2*j],x[0][2*j+1],x[1][2*j],x[1][2*j+1]);
                    result["endpoint_slack_ps"]=named;
                }
                results[i]=result;
            }
        } catch(...) {p.candidate_cache.reset();restore();throw;}
        restore();
    }
    // Publish only after the nominal state and group cache have been
    // restored. The fused rows gather current nominal values on each use.
    if(keep && !key->graphs.empty()) {
        key->fallback=move(fallback);
        p.candidate_cache=move(key);
    }
    return results;
}
