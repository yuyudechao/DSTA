// Persistent host scores for NativeSession. Static check membership is keyed
// by endpoint, independent of launch phase and editable wire sources.
#pragma once
// Both RF minima survive across phases. Only the winning negative RF per
// endpoint and mode is retained for subsequent group pullbacks.
struct GpuSelection {
    unique_ptr<GPU<Pick>> chosen,both;
    unique_ptr<GPU<double>> values;
    unique_ptr<GPU<int>> ids;
    vector<EndpointRef> refs;
    unique_ptr<GPU<EndpointRef>> device_refs;
    int n=0;
    void begin(int total,int count,const vector<int>* dirty=nullptr) {
        n=count;
        GpuTnsCache::reserve(chosen,2*total);
        GpuTnsCache::reserve(both,4*n);
        if(dirty) GpuTnsCache::upload(ids,*dirty);
        GpuTnsCache::upload(values,vector<double>(4*n,INFINITY));
    }
    vector<double> finish(bool partial=false) {
        vector<double> out(4*n);
        if(!n) return out;
        cu(cudaError_t(dsta_pick_rf(n,partial?ids->p:nullptr,values->p,both->p,chosen->p)));
        cu(cudaMemcpy(out.data(),values->p,out.size()*sizeof(double),cudaMemcpyDeviceToHost));
        return out;
    }
};
struct EndpointCache {
    GpuSelection selection;
    bool gpu_last=false;
    vector<double> slack[2];
    vector<Choice> choices[2];
    bool valid=false, winners=false, partial=false;
    vector<int> dirty, offsets, checks, local, ports, ids;
    unique_ptr<GPU<int>> device_ids;
    int evaluated=0;
    double elapsed=0.;
    void touch(int i) { if(i>=0) dirty.push_back(i); }

    void prepare(const Graph& g,const EndpointIndex& ep,bool sparse,bool tape,bool compact) {
        elapsed=0.;
        int n=ep.pins.size();
        partial=valid && sparse && (!tape || winners);
        if(partial) {
            sort(dirty.begin(),dirty.end());
            dirty.erase(unique(dirty.begin(),dirty.end()),dirty.end());
            if(dirty.size()*2>size_t(n)) partial=false;
        }
        evaluated=partial?int(dirty.size()):n;
        // Build the check index once, in Liberty order for exact ties.
        if(offsets.empty()) {
            offsets.resize(n+1);
            for(const auto& c:g.checks) ++offsets[ep.score_index[c.pin/2]+1];
            partial_sum(offsets.begin(),offsets.end(),offsets.begin());
            auto cursor=offsets;
            checks.resize(g.checks.size());
            for(int j=0;j<int(checks.size());j++)
                checks[cursor[ep.score_index[g.checks[j].pin/2]]++]=j;
            local.resize(n);
        }
        if(!partial) {
            winners=tape;
            return;
        }
        ports.clear();
        ids.clear();
        for(int i:dirty) {
            int pin=ep.pins[i];
            if(g.pins[pin].inst<0) ports.push_back(g.pins[pin].type);
            if(!gpu_last && (!tape || compact)) {
                local[i]=ids.size();
                ids.push_back(2*pin);
                ids.push_back(2*pin+1);
            }
            for(int h=0;h<2;h++) for(int rf:{0,1}) {
                slack[h][2*i+rf]=INFINITY;
                if(winners) choices[h][2*i+rf]={};
            }
        }
        if(!gpu_last && (!tape || compact)) device_ids=make_unique<GPU<int>>(ids);
    }

    // Retain ordered FP64 prefix checkpoints. A changed TNS prefix may
    // require replaying a suffix, even if all later local scores are intact.
    static constexpr int width=128;
    struct Block {
        int pins=0, rf[2]{};
        double wns[2]{}, prefix[2]{};
    };
    vector<Block> blocks;
    vector<double> worst[2];
    vector<double> metrics;
    const vector<double>& summarize(int n) {
        if(partial && dirty.empty()) return metrics;
        if(!partial) {
            blocks.resize((n+width-1)/width);
            for(auto& v:worst) v.resize(n);
        }
        int first=blocks.size(),last=-1;
        auto update=[&](int b) {
            auto& z=blocks[b];
            z.pins=0;
            for(int h=0;h<2;h++) {z.rf[h]=0;z.wns[h]=0.;}
            for(int i=b*width;i<min(n,(b+1)*width);++i) {
                int valid=0;
                for(int h=0;h<2;h++) {
                    double x=slack[h][2*i],y=slack[h][2*i+1];
                    int rf=isfinite(x)+isfinite(y);
                    z.rf[h]+=rf;valid+=rf;
                    worst[h][i]=min({0.,x,y});
                    z.wns[h]=min(z.wns[h],worst[h][i]);
                }
                z.pins+=valid!=0;
            }
            first=min(first,b);last=b;
        };
        if(partial) {
            for(int i:dirty) if(i/width!=last) update(i/width);
        } else for(int b=0;b<int(blocks.size());b++) update(b);
        metrics.assign(7,0.);
        for(int h=0;h<2;h++) {
            double sum=first?blocks[first-1].prefix[h]:0.;
            for(int b=first;b<int(blocks.size());b++) {
                for(int i=b*width;i<min(n,(b+1)*width);++i) sum+=worst[h][i];
                if(partial && b>=last && sum==blocks[b].prefix[h]) break;
                blocks[b].prefix[h]=sum;
            }
            for(auto& z:blocks) {
                metrics[3*h]=min(metrics[3*h],z.wns[h]);
                metrics[3*h+2]+=z.rf[h];
                if(!h) metrics[6]+=z.pins;
            }
            if(!blocks.empty()) metrics[3*h+1]=blocks.back().prefix[h];
        }
        valid=true;
        return metrics;
    }
};
