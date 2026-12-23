// Transactional overlay of the nets touched by one absolute trial.
// Header included after Clocks. Views into names are owned by the trial.
#pragma once
// Lazy open-addressed index over immutable nominal DEF names. Building
// millions of per-net map nodes used to dominate the first batch.
struct NetNames {
    const Graph* graph=nullptr;
    vector<int> slots;
    void build(const Graph& g) {
        if(graph) return;
        size_t n=1;
        while(n<2ULL*g.base_nets) n*=2;
        slots.assign(n,-1);
        #pragma omp parallel for schedule(static) if(g.base_nets>=32768)
        for(int i=0;i<g.base_nets;i++) {
            size_t j=hash<View>{}(g.nets[i].name)&(n-1);
            for(;;j=(j+1)&(n-1)) {
                int empty=-1;
                if(__atomic_compare_exchange_n(&slots[j],&empty,i,false,__ATOMIC_RELAXED,__ATOMIC_RELAXED)) break;
            }
        }
        graph=&g;
    }
    int find(View name) const {
        if(!graph) return -1;
        size_t mask=slots.size()-1;
        int first=INT_MAX;
        for(size_t j=hash<View>{}(name)&mask;slots[j]>=0;j=(j+1)&mask) {
            int i=slots[j];
            if(graph->nets[i].name==name) first=min(first,i);
        }
        return first==INT_MAX?-1:first;
    }
    bool count(View name) const {return find(name)>=0;}
    int at(View name) const {
        int i=find(name);
        require(i>=0,"Unknown net "+string(name));
        return i;
    }
};
struct BufferSpec {
    string instance,master,net,new_net,orientation;
    pair<int,int> position;
    vector<string> sinks;
    explicit BufferSpec(py::dict d):
        instance(d["instance"].cast<string>()),master(d["master"].cast<string>()),
        net(d["net"].cast<string>()),new_net(d["new_net"].cast<string>()),
        orientation(d.contains("orientation")?d["orientation"].cast<string>():"N"),
        position(d["position"].cast<pair<int,int>>()),sinks(d["sinks"].cast<vector<string>>()) {}
    bool operator==(const BufferSpec& b) const {
        return tie(instance,master,net,new_net,orientation,position,sinks)==
               tie(b.instance,b.master,b.net,b.new_net,b.orientation,b.position,b.sinks);
    }
};
struct BufferTrial {
    vector<BufferSpec> specs;
    vector<string> deletions;
    map<int,Net> saved;
    map<int,Instance> cells;
    map<int,Pin> pins;
    map<int,int> disconnected; // DEF instance -> disconnected input
    map<string,int> named;
    set<int> dead_nets;
    unordered_map<int,int> routes;
    vector<Graph::Stage> stages;
    int added=0,removed=0;
    set<int> split_nets;
    bool clock_edit=false,clock_split=false;
    // Swap back to the nominal connectivity or reinstate the trial after a
    // rejected edit. Physical parameters are committed separately in patch().
    void exchange(Graph& g) {
        for(auto& [i,n]:saved) swap(n,g.nets[i]);
        for(auto& [i,c]:cells) swap(c,g.inst[i]);
        for(auto& [i,p]:pins) swap(p,g.pins[i]);
        g.routed.swap(routes);
        if (!stages.empty()) stages.swap(g.inserted);
        swap(added,g.added);swap(removed,g.removed);
        g.interleaved=g.added>0;
    }
    static pair<int,int> ports(const Graph& g,int mid) {
        const Master& m=g.tech.masters[mid];
        auto bad="Expected a non-inverting two-pin buffer: "+m.name;
        require(m.pins.size()==2 && !m.latch && m.checks.empty() && m.arcs.size()==2,bad);
        int a=m.pins[0].output, y=1-a;
        int f=m.pins[y].function;
        require(!m.pins[a].output && m.pins[y].output && f>=0 &&
                m.functions[f].code==vector<int>{a} && !g.cfg.case_pins.count(m.pins[a].name),bad);
        int seen=0;
        for (const auto& arc:m.arcs) {
            require(arc.a==a && arc.b==y && arc.fr==arc.to && !arc.launch && arc.enable<0,bad);
            seen|=1<<arc.fr;
        }
        require(seen==3,bad);
        return {a,y};
    }
    void apply(Graph& g,const NetNames& index,const vector<unique_ptr<Clocks>>& clocks) {
        require(specs.size()<=size_t(g.cfg.buffer_capacity),"Increase NativeSession buffer_capacity");
        auto touch=[&](int i,bool split=false)->Net& {
            require(i>=0 && !dead_nets.count(i),"Cannot edit a removed net");
            auto& n=g.nets[i];
            if(split) split_nets.insert(i);
            if (!saved.count(i) || split) {
                if (i<g.base_nets) {
                    bool clk=n.clock;
                    int root=2*n.pins.front();
                    for(auto& c:clocks) clk|=c->reachable[root] || c->reachable[root+1];
                    require(g.net_logic[i]<0,"Cannot edit a constant net: "+string(n.name));
                    clock_edit|=clk;
                    clock_split|=clk && split;
                }
                saved.try_emplace(i,n);
            }
            g.routed[n.pins.front()]=i;
            return n;
        };
        auto rewire=[&](int p,int net) {
            pins.try_emplace(p,g.pins[p]);
            g.pins[p].net=net;
        };
        for (const auto& name:deletions) {
            auto it=g.inst_map.find(name);
            require(it!=g.inst_map.end() && !disconnected.count(it->second),"Unknown or duplicate buffer "+name);
            auto& cell=g.inst[it->second];
            auto [a,y]=ports(g,cell.master);
            int u=cell.pins[a],v=cell.pins[y];
            require(u>=0 && v>=0,"Unconnected buffer "+name);
            int ni=g.pins[u].net,no=g.pins[v].net;
            require(ni!=no,"Buffer loop");
            require(g.nets[ni].clock==g.nets[no].clock,"Buffer crosses DEF clock and signal nets");
            auto& before=touch(ni).pins;
            auto& after=touch(no).pins;
            auto pos=find(before.begin()+1,before.end(),u);
            require(pos!=before.end() && after.front()==v,"Invalid buffer connectivity "+name);
            before.erase(pos);
            for(auto j=after.begin()+1;j!=after.end();++j) {
                before.push_back(*j);
                rewire(*j,ni);
            }
            after.resize(1);
            disconnected.emplace(it->second,u);
            dead_nets.insert(no);
            g.routed[v]=-1;
            g.removed++;
        }
        set<string> names;
        if(!specs.empty()) stages=g.inserted;
        for (int i=0;i<int(specs.size());i++) {
            const auto& b=specs[i];
            require(!b.instance.empty() && !g.inst_map.count(b.instance) && names.insert(b.instance).second,
                    "Duplicate or empty inserted instance "+b.instance);
            require(!b.new_net.empty() && !index.count(b.new_net) && !named.count(b.new_net),
                    "Duplicate or empty inserted net "+b.new_net);
            require(index.count(b.net) || named.count(b.net),"Unknown source net "+b.net);
            int ni=named.count(b.net)?named.at(b.net):index.at(b.net);
            auto& src=touch(ni,true).pins;
            int p=g.base_pins+2*i,cell=g.base_inst+i,no=g.base_nets+i;
            auto& dst=touch(no,true);
            auto mi=g.tech.index.find(b.master);
            require(mi!=g.tech.index.end(),"Unknown buffer master "+b.master);
            auto [a,y]=ports(g,mi->second);
            const auto& orient=b.orientation;
            require(orient=="N" || orient=="FN" || orient=="S" || orient=="FS","Invalid buffer orientation");
            Location loc{b.position.first/g.units,b.position.second/g.units,
                         orient=="S" || orient=="FN",orient=="S" || orient=="FS"};
            cells.emplace(cell,g.inst[cell]);
            auto& inst=g.inst[cell];
            inst={b.instance,mi->second,loc,vector<int>(2)};
            inst.pins[a]=p;inst.pins[y]=p+1;
            for(int k:{a,y}) {
                int pin=inst.pins[k];
                rewire(pin,k==a?ni:no);
                g.pins[pin].type=k;
                Graph::locate(g.pins[pin],g.tech.masters[mi->second].pins[k],loc);
            }
            set<string> requested(b.sinks.begin(),b.sinks.end());
            require(!requested.empty() && requested.size()==b.sinks.size(),"Expected unique nonempty sink list");
            dst.name=b.new_net;
            dst.clock=g.nets[ni].clock;
            auto out=src.begin()+1;
            for(auto pos=out;pos!=src.end();++pos) {
                if(requested.erase(g.name(*pos))) {
                    dst.pins.push_back(*pos);
                    rewire(*pos,no);
                } else *out++=*pos;
            }
            require(requested.empty(),"Sink not found on "+b.net);
            src.erase(out,src.end());
            src.push_back(p);
            named.emplace(b.new_net,no);
            g.added++;
        }
        // A later insertion can move the input of an earlier one. Walk the
        // resulting buffer forest from original drivers, independent of list order.
        for(int i=0;i<g.added;i++) {
            int driver=g.nets[g.pins[g.base_pins+2*i].net].pins.front(),depth=1;
            while(driver>=g.base_pins) {
                require(depth<=2*g.added,"Buffer cycle");
                driver=g.nets[g.pins[driver-1].net].pins.front();
                depth+=2;
            }
            g.inserted[2*i]={driver,depth};
            g.inserted[2*i+1]={driver,depth+1};
        }
        g.interleaved=g.added>0;
    }
};
