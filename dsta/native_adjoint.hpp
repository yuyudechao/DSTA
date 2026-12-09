// First-order pullback for the hard, finite-K physical timing objective.
// Included after Graph, Schedule and Clocks (their storage owns all views).
#pragma once
enum Expression { CheckClock, CheckInput, LatchOpen, Constant, PortData, PortReg, PortInput };
struct Choice {
    int phase = -1, check = -1, expression = Constant, rank=0, common=-1;
};
struct PhaseTape {
    const Clocks *clock = nullptr, *opposite = nullptr;
    vector<double> at[2], sl[2], extra[2];
    vector<I> tags[2];
    ReverseView device[2]{};
    vector<int> pred;
    const vector<int>* electric_levels=nullptr;
    shared_ptr<vector<int>> slew_parent;
    shared_ptr<vector<rcmodel::Result>> samples; // ordered arc x early/late
};

struct ElectricalJacobian {
    int gate = -1;
    double input = 0., cap = 0.;
    rcmodel::Result dx{}, dy{};
};
using Jacobians = unordered_map<size_t, ElectricalJacobian>;

struct PhysicalPullback {
    const Graph &g;
    const Schedule &s;
    const PhaseTape &tape;
    int h, K;
    const Clocks *clock; // CPU capture/CRPR clock cone or GPU data sweep
    vector<double> &dload;
    vector<double> &ddelay;
    Jacobians &jacobians;
    struct Seed {
        double slew = 0., clock_at = 0.;
        map<int, double> delay, arrival;
    };
    map<int, Seed, greater<int>> pending; // destination slots in reverse topological order

    double slew(int v) const { return clock && !clock->shared ? clock->time(v).slew[h] : tape.sl[h][v]; }
    void slew_seed(int v, double w) {
        if (w && s.slot[v] >= 0)
            pending[s.slot[v]].slew += w;
    }
    int slew_parent(int v) const {
        if (clock && !clock->shared)
            return clock->time(v).slew_parent[h];
        int j=(*tape.slew_parent)[2*v+h];
        return j<0?-1:s.order[j];
    }
    void clock_arrival(int v, double weight) {
        if (weight && s.slot[v] >= 0)
            pending[s.slot[v]].clock_at += weight;
    }
    // Rank >= 0 selects a retained physical launch tag. Negative ranks select
    // a primary-input budget (-1) or a register budget excluding latency (-2).
    double arrival(int v, int rank) const {
        int cols = (!h && g.cfg.budget) ? 3 : 1;
        if (rank <= 0)
            return tape.at[h][cols * v - rank];
        return tape.extra[h][size_t(K - 1) * v + rank - 1];
    }
    void path(int v, int rank, double weight) {
        if (weight && s.slot[v] >= 0)
            pending[s.slot[v]].arrival[rank] += weight;
    }
    void propagate_arrival(int slot, int v, int rank, double weight, Seed &seed) {
        int winner = -1, parent_rank = 0;
        I wanted = rank < 0 ? 0 : tape.tags[h][size_t(K) * v + rank];
        double best = h ? INFINITY : -INFINITY;
        if(!tape.pred.empty()) {
            int lane=rank>=0?rank:K-1-rank;
            int proof=tape.pred[(size_t(v)*2+h)*(K+2)+lane];
            if(proof>=0) {winner=s.order[proof/(K+2)];int p=proof%(K+2);parent_rank=p<K?p:K-1-p;}
        } else for (I j = s.row[slot]; j < s.row[slot + 1]; j++) {
            int e = s.order[j];
            const auto &a = g.arcs[e];
            if(a.electrical_only || a.constant_mask) continue;
            const auto sample = (*tape.samples)[2 * j + h];
            if (!isfinite(sample.slew))
                continue;
            double delay = sample.delay + g.arc_shift(e);
            int width = (a.launch || g.pins[a.s / 2].inst < 0 || rank < 0) ? 1 : K;
            for (int k = 0; k < width; k++) {
                int r = rank < 0 ? rank : k;
                double at = arrival(a.s, r);
                if (!isfinite(at))
                    continue;
                I tag = a.launch ? tape.clock->id[a.s] : tape.tags[h][size_t(K) * a.s + k];
                if (rank >= 0 && tag != wanted)
                    continue;
                double value = (a.launch && r == -2 ? 0. : at) + delay;
                if (h ? value < best : value > best) {
                    best = value;
                    winner = e;
                    parent_rank = r;
                }
            }
        }
        require(winner >= 0, "Cannot reconstruct retained native launch");
        const auto &arc = g.arcs[winner];
        ddelay[winner] += weight;
        seed.delay[winner] += weight;
        if (rank != -2 || !arc.launch)
            path(arc.s, parent_rank, weight);
    }
    rcmodel::Result evaluate_gate(int e, double input, double cap_delta, rcmodel::Drive &drive) const {
        const auto &a = g.arcs[e];
        int rf = a.d % 2, n = g.nets.size(), lane = (2 * h + rf) * n + a.net;
        const double *th = g.thresholds(a.d / 2).data() + 5 * rf;
        auto lookup = [&](double c) {
            return rcmodel::Result{g.tech.tables[a.t].value(input, c),
                                   max(0., g.tech.tables[a.st].value(input, c))};
        };
        return rcmodel::cell(lookup, g.caps[lane] + cap_delta, g.caps[4 * n + lane], g.caps[8 * n + lane],
                             th[0], th[1], th[2], th[3], drive);
    }
    // For a wire, differentiate the receiver waveform *composed* with its
    // driving arc. This carries poles, ramp width and threshold time through
    // the sweep, including when the delay and slew predecessor differ.
    void local(int e, double wd, double ws) {
        const auto &a = g.arcs[e];
        int gate = a.t >= 0 ? e : slew_parent(a.s);
        if (gate < 0)
            return; // primary-input waveform is a fixed boundary
        const auto &driver = g.arcs[gate];
        int n = g.nets.size(), lane = (2 * h + driver.d % 2) * n + driver.net;
        double tr = slew(driver.s);
        auto eval = [&](double input, double delta) {
            rcmodel::Drive wave{};
            auto value = evaluate_gate(gate, input, delta, wave);
            if (gate != e) {
                const double *th = g.thresholds(a.s / 2).data() + 5 * (a.d % 2);
                value = rcmodel::wire(value.slew, h ? a.early_wire : a.wire, th[0], th[1], th[2], th[3],
                                      false, wave);
                auto [scale, shift] = g.receiver_scale(a.s, a.d);
                value.delay += shift * value.slew;
                value.slew *= scale;
            }
            return value;
        };
        auto &j = jacobians[size_t(e) * 2 + h];
        if (j.gate != gate || j.input != tr || j.cap != g.caps[lane]) {
            j.gate = gate;
            j.input = tr;
            j.cap = g.caps[lane];
            auto nominal=eval(tr,0.);
            if (s.slot[driver.s] >= 0)
                j.dx=rcmodel::local_partial([&](double x){return eval(tr+x,0.);},nominal,1.e-6*max(1.,abs(tr)),tr);
            j.dy=rcmodel::local_partial([&](double y){return eval(tr,y);},nominal,1.e-6*max(1.,g.caps[lane]),
                                        g.caps[lane]-g.caps[4*n+lane]);
        }
        slew_seed(driver.s, wd * j.dx.delay + ws * j.dx.slew);
        dload[driver.net] += wd * j.dy.delay + ws * j.dy.slew;
    }
    void finish_device() {
        if(pending.empty()) return;
        vector<ReverseSeed> seeds;
        for(auto& [slot,seed]:pending) {
            int pin=s.nodes[2*slot];
            for(auto [rank,w]:seed.arrival) if(w) seeds.push_back({pin,rank,w});
            if(seed.slew) seeds.push_back({pin,-3,seed.slew});
        }
        const size_t n=2*g.pins.size();
        GPU<double> adj(n*(K+2)),sa(n),dc(dload.size()),dd(ddelay.size());
        adj.zero();sa.zero();dc.zero();dd.zero();
        GPU<ReverseSeed> ds(seeds);
        cu(cudaError_t(dsta_seed(seeds.size(),ds.p,K+2,adj.p,sa.p)));
        for(int l=int(s.levels.size())-2;l>=0;l--)
            cu(cudaError_t(dsta_reverse_level(tape.device[h],s.levels[l],s.levels[l+1]-s.levels[l],tape.electric_levels?1:0,adj.p,sa.p,dc.p,dd.p)));
        if(tape.electric_levels) {
            const auto& levels=*tape.electric_levels;
            for(int l=int(levels.size())-2;l>=0;l--)
                cu(cudaError_t(dsta_reverse_level(tape.device[h],levels[l],levels[l+1]-levels[l],2,adj.p,sa.p,dc.p,dd.p)));
        }
        auto loads=dc.get(),delays=dd.get();
        for(size_t i=0;i<loads.size();i++) dload[i]+=loads[i];
        for(size_t i=0;i<delays.size();i++) ddelay[i]+=delays[i];
    }
    void finish() {
        while (!pending.empty()) {
            auto entry = pending.extract(pending.begin());
            int slot = entry.key(), v = s.nodes[2 * slot];
            auto &seed = entry.mapped();
            for (auto [rank, w] : seed.arrival)
                if (w)
                    propagate_arrival(slot, v, rank, w, seed);
            if (seed.clock_at) {
                int e = clock->time(v).arrival_parent[h];
                if (e >= 0) {
                    ddelay[e] += seed.clock_at;
                    seed.delay[e] += seed.clock_at;
                    clock_arrival(g.arcs[e].s, seed.clock_at);
                }
            }
            int st = seed.slew ? slew_parent(v) : -1;
            if (st >= 0)
                seed.delay.try_emplace(st, 0.);
            for (auto [e, wd] : seed.delay)
                if (wd || (e == st && seed.slew))
                    local(e, wd, e == st ? seed.slew : 0.);
        }
    }
};

py::dict reverse_native(const Graph &g, const Schedule &s, int K, const vector<PhaseTape> &phases,
                        const vector<Choice> (&choices)[2], const vector<double> (&slack)[2],
                        Jacobians &jacobians,const vector<int>& endpoint_pins) {
    vector<double> dc[2], dd[2];
    for (int check = 0; check < 2; check++) {
        dc[check].resize(g.nets.size());
        dd[check].resize(g.arcs.size());
        vector<vector<int>> active(phases.size());
        int worst = -1;
        for (int pin:endpoint_pins) {
            int v = 2 * pin + (slack[check][2 * pin + 1] < slack[check][2 * pin]);
            if (slack[check][v] >= 0.)
                continue;
            if (g.cfg.objective == "tns")
                active[choices[check][v].phase].push_back(v);
            else if (worst < 0 || slack[check][v] < slack[check][worst])
                worst = v;
        }
        if (worst >= 0)
            active[choices[check][worst].phase].push_back(worst);
        for (size_t i = 0; i < phases.size(); i++) {
            if (active[i].empty())
                continue;
            const auto &p = phases[i];
            int h = check, other = 1 - h;
            PhysicalPullback data{g, s, p, h, K, nullptr, dc[h], dd[h], jacobians},
                capture_data{g, s, p, other, K, nullptr, dc[h], dd[h], jacobians};
            PhysicalPullback same{g, s, p, other, K, p.clock, dc[h], dd[h], jacobians},
                opp{g, s, p, other, K, p.opposite, dc[h], dd[h], jacobians};
            PhysicalPullback launch_clock{g,s,p,h,K,p.clock,dc[h],dd[h],jacobians},
                             opposite_clock{g,s,p,h,K,p.opposite,dc[h],dd[h],jacobians};
            double sign = h ? 1. : -1.;
            for (int v : active[i]) {
                const Choice &choice = choices[h][v];
                int expr = choice.expression;
                if (expr == Constant)
                    continue;
                if (expr == PortData || expr == PortInput || expr == PortReg) {
                    data.path(v, expr == PortData ? 0 : expr == PortInput ? -1 : -2, sign);
                    continue;
                }
                const auto &c = g.checks[choice.check];
                int ck = expr == LatchOpen ? c.ck ^ 1 : c.ck;
                auto &clock = p.clock->reachable[ck] ? same : opp;
                if (expr != LatchOpen && c.tab >= 0) {
                    const auto &table = g.tech.tables[c.tab];
                    double x = data.slew(v), y = clock.slew(ck);
                    // NLDM is bilinear within each grid cell, including extrapolation.
                    size_t a =
                        clamp<int>(upper_bound(table.x.begin(), table.x.end(), x) - table.x.begin() - 1, 0,
                                   table.x.size() - 2);
                    size_t b =
                        clamp<int>(upper_bound(table.y.begin(), table.y.end(), y) - table.y.begin() - 1, 0,
                                   table.y.size() - 2);
                    data.slew_seed(v, -(table.value(table.x[a + 1], y) - table.value(table.x[a], y)) /
                                          (table.x[a + 1] - table.x[a]));
                    clock.slew_seed(ck, -(table.value(x, table.y[b + 1]) - table.value(x, table.y[b])) /
                                            (table.y[b + 1] - table.y[b]));
                }
                if (expr == CheckInput) {
                    data.path(v, -1, -1.);
                    continue;
                }
                clock.clock_arrival(ck, -sign);
                int common=choice.common;
                data.path(v,choice.rank,sign);
                if(common!=-1 && !p.clock->reachable[c.ck]) {
                    bool source=common>=0;
                    int pin=source?common:-2-common;
                    const auto& x=(source?p.clock:p.opposite)->time(pin);
                    double w=(x.at[h]>x.at[other])-(x.at[h]<x.at[other]);
                    (source?launch_clock:opposite_clock).clock_arrival(pin,w);
                    (source?same:opp).clock_arrival(pin,-w);
                } else if (common >= 0) {
                    double diff = data.arrival(common, 0) - capture_data.arrival(common, 0);
                    double w = (diff > 0.) - (diff < 0.);
                    if (w) {
                        data.path(common, 0, w);
                        capture_data.path(common, 0, -w);
                    }
                }
            }
            bool use_gpu=g.cfg.graph_slew && (g.cfg.reverse=="gpu" ||
                         (g.cfg.reverse=="auto" && active[i].size()>=512 && s.order.size()>2000000 && g.cfg.objective=="tns"));
            if(use_gpu) data.finish_device(); else data.finish();
            if(g.cfg.reverse=="gpu" && use_gpu) capture_data.finish_device(); else capture_data.finish();
            launch_clock.finish();opposite_clock.finish();
            same.finish();
            opp.finish();
        }
    }
    py::dict out;
    if (g.cfg.dense) {
        py::list nets, pins;
        for (const auto &net : g.nets)
            nets.append(py::str(string(net.name)));
        for (size_t i = 0; i < g.pins.size(); i++)
            pins.append(py::str(g.name(i)));
        py::array_t<int> src(g.arcs.size()), dst(g.arcs.size()), dt(g.arcs.size());
        for (size_t i = 0; i < g.arcs.size(); i++) {
            src.mutable_data()[i] = g.arcs[i].s;
            dst.mutable_data()[i] = g.arcs[i].d;
            dt.mutable_data()[i] = g.arcs[i].t;
        }
        out["net_names"] = nets;
        out["pin_names"] = pins;
        out["edge_src_rf"] = src;
        out["edge_dst_rf"] = dst;
        out["edge_delay_table"] = dt;
        for (int h = 0; h < 2; h++) {
            py::array_t<double> loads(dc[h].size()), delays(dd[h].size());
            copy(dc[h].begin(), dc[h].end(), loads.mutable_data());
            copy(dd[h].begin(), dd[h].end(), delays.mutable_data());
            out[h ? "hold_dload" : "setup_dload"] = loads;
            out[h ? "hold_ddelay" : "setup_ddelay"] = delays;
        }
        return out;
    }
    vector<string> nets, src, dst;
    vector<int> edge_ids, src_rf, dst_rf;
    vector<double> load[2], delay[2];
    for (size_t i = 0; i < g.nets.size(); i++)
        if (dc[0][i] || dc[1][i]) {
            nets.emplace_back(g.nets[i].name);
            for (int h = 0; h < 2; h++)
                load[h].push_back(dc[h][i]);
        }
    for (size_t i = 0; i < g.arcs.size(); i++)
        if (dd[0][i] || dd[1][i]) {
            auto &a = g.arcs[i];
            edge_ids.push_back(i);
            src.emplace_back(g.name(a.s / 2));
            dst.emplace_back(g.name(a.d / 2));
            src_rf.push_back(a.s % 2);
            dst_rf.push_back(a.d % 2);
            for (int h = 0; h < 2; h++)
                delay[h].push_back(dd[h][i]);
        }
    out["net_names"] = nets;
    out["edge_ids"] = edge_ids;
    out["src_pin"] = src;
    out["dst_pin"] = dst;
    out["src_rf"] = src_rf;
    out["dst_rf"] = dst_rf;
    out["setup_dload"] = load[0];
    out["hold_dload"] = load[1];
    out["setup_ddelay"] = delay[0];
    out["hold_ddelay"] = delay[1];
    return out;
}
