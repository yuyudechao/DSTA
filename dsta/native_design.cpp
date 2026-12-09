// Flat DEF linker and level scheduler for default, uncalibrated CUDA inference.
// The forward kernel is shared with the differentiable PyTorch implementation.
#include "rc_waveform.hpp"
#include "native_reverse.hpp"
#include "steiner_rc.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <cuda_runtime_api.h>
#include <fnmatch.h>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <omp.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <set>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <vector>
namespace py = pybind11;
using namespace std;
using I = int64_t;
using View = string_view;
using Clock = chrono::steady_clock;
double seconds(Clock::time_point t) { return chrono::duration<double>(Clock::now() - t).count(); }
void require(bool ok, const string &msg) {
    if (!ok)
        throw runtime_error(msg);
}
void cu(cudaError_t e) {
    if (e != cudaSuccess)
        throw runtime_error(cudaGetErrorString(e));
}
extern "C" int dsta_forward_rc(int, int, int, int, int, int, const I *, const I *, const I *, const double *,
                               const double *, const double *, const double *, const I *, const double *,
                               const double *, const double *, const double *, double *, double *, double *,
                               double *, I *, I *, const float *, const float *, double *, double *,
                               rcmodel::Drive *, rcmodel::Drive *, void *, int, int, const int *, const int *, const I *, bool, int*, int*, cudaStream_t);
extern "C" int dsta_choose(int, int, int, int, int, int, const I *, const I *, const I *, const I *,
                           const double *, const double *, const double *, double *, cudaStream_t);
// Exclusive transfer timings synchronize the default stream only for a profile.
struct Profile {
    bool enabled = false;
    double upload = 0., download = 0., forward = 0., endpoint = 0., rc = 0., def = 0., clocks = 0.;
    double transfers() const { return upload+download; }
};
thread_local Profile profile;
Clock::time_point boundary() {
    if (profile.enabled) cu(cudaDeviceSynchronize());
    return Clock::now();
}
template <class T> struct GPU {
    T *p = nullptr;
    size_t n;
    explicit GPU(size_t size) : n(size) {
        if (n)
            cu(cudaMalloc(reinterpret_cast<void **>(&p), n * sizeof(T)));
    }
    explicit GPU(const vector<T> &v) : GPU(v.size()) { put(v); }
    GPU(const GPU &) = delete;
    ~GPU() {
        if (p)
            cudaFree(p);
    }
    void put(const vector<T> &v) {
        require(v.size() == n, "GPU buffer shape");
        if (n) {
            auto stamp = boundary();
            cu(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
            if (profile.enabled) { cu(cudaDeviceSynchronize()); profile.upload += seconds(stamp); }
        }
    }
    vector<T> get() {
        vector<T> v(n);
        if (n) {
            auto stamp = boundary();
            cu(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
            if (profile.enabled) { cu(cudaDeviceSynchronize()); profile.download += seconds(stamp); }
        }
        return v;
    }
    void zero() {
        if (n)
            cu(cudaMemset(p, 0, n * sizeof(T)));
    }
};
struct Lut {
    vector<double> x, y, z;
    double value(double a, double b) const {
        int i = clamp(int(upper_bound(x.begin(), x.end(), a) - x.begin()) - 1, 0, int(x.size()) - 2);
        int j = clamp(int(upper_bound(y.begin(), y.end(), b) - y.begin()) - 1, 0, int(y.size()) - 2);
        int w = y.size();
        double u = (a - x[i]) / (x[i + 1] - x[i]), v = (b - y[j]) / (y[j + 1] - y[j]);
        double l = z[i * w + j] + v * (z[i * w + j + 1] - z[i * w + j]),
               r = z[(i + 1) * w + j] + v * (z[(i + 1) * w + j + 1] - z[(i + 1) * w + j]);
        return l + u * (r - l);
    }
};
struct PinType {
    string name;
    bool output;
    double cap, delta[4], x, y, w, h;
    int gate;
    bool clock_input = false;
    int constant=-1, function=-1;
};
struct CellArc {
    int a, b, fr, to, t, st, launch, enable;
};
struct CheckType {
    int ck, d, fr, to, hold, t, enable;
};
#include "liberty_condition.hpp"
struct Master {
    vector<Condition> conditions, functions;
    string name;
    vector<PinType> pins;
    unordered_map<string, int> bypin;
    array<double, 10> thresholds;
    bool latch = false;
    vector<CellArc> arcs;
    vector<CheckType> checks;
};
struct Tech {
    vector<Master> masters;
    unordered_map<string, int> index;
    vector<Lut> tables;
    explicit Tech(py::list packs) {
        for (auto item : packs) {
            auto pack = py::cast<py::tuple>(item);
            auto shapes = pack[1].cast<py::array_t<int>>().unchecked<2>();
            auto data = pack[2].cast<py::array_t<double>>();
            const double *pos = data.data();
            int base = tables.size();
            for (int i = 0; i < shapes.shape(0); i++) {
                int x = shapes(i, 0), y = shapes(i, 1);
                require(x >= 2 && y >= 2, "Invalid LUT");
                Lut t;
                t.x.assign(pos, pos + x);
                pos += x;
                t.y.assign(pos, pos + y);
                pos += y;
                t.z.assign(pos, pos + x * y);
                pos += x * y;
                tables.push_back(move(t));
            }
            for (auto pair : pack[0].cast<py::dict>()) {
                Master m;
                m.name = py::str(pair.first);
                auto obj = pair.second.cast<py::dict>();
                m.thresholds = obj["thresholds"].cast<array<double, 10>>();
                m.latch = obj["latch"].cast<bool>();
                for (auto p : obj["pins"].cast<py::dict>()) {
                    string name = py::str(p.first);
                    auto a = p.second.cast<py::list>();
                    PinType pin{name,
                                a[0].cast<string>() == "output",
                                a[1].cast<double>(),
                                {},
                                a[6].cast<double>(),
                                a[7].cast<double>(),
                                a[8].cast<double>(),
                                a[9].cast<double>(),
                                a[10].cast<int>()};
                    for (int i = 0; i < 4; i++)
                        pin.delta[i] = a[2 + i].cast<double>();
                    pin.constant=a[11].cast<int>();
                    m.bypin.emplace(name, m.pins.size());
                    m.pins.push_back(move(pin));
                }
                for(auto p:obj["pins"].cast<py::dict>()) {
                    auto& pin=m.pins[m.bypin.at(py::str(p.first))];
                    auto fields=p.second.cast<py::list>();
                    if(!pin.output || fields.size()<13) continue;
                    auto expr=fields[12].cast<string>();
                    if(!expr.empty()) {
                        pin.function=m.functions.size();m.functions.emplace_back(expr,m.bypin);
                    }
                }
                map<string,int> ids;
                auto condition=[&](py::handle item) {
                    string expr=py::cast<string>(item);if(expr.empty()) return -1;
                    auto it=ids.find(expr);if(it!=ids.end()) return it->second;
                    int id=m.conditions.size();m.conditions.emplace_back(expr,m.bypin);
                    ids.emplace(expr,id);return id;
                };
                for (auto h : obj["arcs"].cast<py::list>()) {
                    auto a = h.cast<py::list>();
                    m.arcs.push_back({m.bypin.at(a[0].cast<string>()), m.bypin.at(a[1].cast<string>()),
                                      a[2].cast<int>(), a[3].cast<int>(), base + a[4].cast<int>(),
                                      base + a[5].cast<int>(), a[6].cast<int>(), condition(a[7])});
                }
                for (auto h : obj["checks"].cast<py::list>()) {
                    auto a = h.cast<py::list>();
                    m.checks.push_back({m.bypin.at(a[0].cast<string>()), m.bypin.at(a[1].cast<string>()),
                                        a[2].cast<int>(), a[3].cast<int>(), a[4].cast<int>(),
                                        base + a[5].cast<int>(), condition(a[6])});
                }
                for (const auto &arc : m.arcs)
                    if (arc.launch)
                        m.pins[arc.a].clock_input = true;
                // Placement RC uses register-clock-to-Q drivers to classify leaf clocks.
                // A macro write clock can constrain input pins without launching any Q.
                require(index.emplace(m.name, masters.size()).second, "Duplicate Liberty master " + m.name);
                masters.push_back(move(m));
            }
        }
    }
};
struct Tokens {
    View s;
    View pop() {
        size_t i = s.find_first_not_of(" \r\n\t");
        if (i == View::npos) {
            s = {};
            return {};
        }
        s.remove_prefix(i);
        size_t j = s.find_first_of(" \r\n\t");
        if (j == View::npos)
            j = s.size();
        View v = s.substr(0, j);
        s.remove_prefix(j);
        return v;
    }
};
template <class F> void records(const string &text, const string &group, F visit) {
    size_t start = text.find("\n" + group + " ");
    require(start != string::npos, "Missing DEF section " + group);
    size_t pos = text.find(';', start) + 1, end = text.find("\nEND " + group, pos);
    require(end != string::npos, "Truncated DEF section " + group);
    while (pos < end) {
        size_t stop = text.find(';', pos);
        if (stop == string::npos || stop > end)
            break;
        Tokens t{View(text.data() + pos, stop - pos)};
        require(t.pop() == "-", "Invalid DEF record");
        visit(t);
        pos = stop + 1;
    }
}
struct Location {
    double x, y;
    bool flip_x, flip_y;
};
Location location(Tokens &t, double units) {
    for (View v = t.pop(); !v.empty(); v = t.pop())
        if (v == "PLACED" || v == "FIXED" || v == "COVER") {
            require(t.pop() == "(", "Missing DEF placement");
            double x = stod(string(t.pop())) / units, y = stod(string(t.pop())) / units;
            require(t.pop() == ")", "Invalid DEF placement");
            auto o = t.pop();
            if(o!="N" && o!="S" && o!="FN" && o!="FS") throw runtime_error("Unsupported DEF orientation "+string(o));
            return {x, y, o == "S" || o == "FN", o == "S" || o == "FS"};
        }
    throw runtime_error("Unplaced DEF instance or port");
}
struct Instance {
    View name;
    int master;
    Location p;
    vector<int> pins;
};
struct Port {
    View name;
    bool input;
    Location p;
    int pin = -1;
};
struct Pin {
    int inst, type, net;
    double x, y;
};
struct Net {
    View name;
    vector<int> pins;
    bool clock;
};
struct Arc {
    int s, d, t, st, net;
    bool launch;
    double wire;
    double early_wire = 0.;
    bool electrical_only=false, latch_data=false, constant_mask=false;
};
struct Check {
    int pin, ck, hold, tab;
};
struct Domain {
    string port;
    double period;
    bool io;
    double fall;
};
struct Config {
    vector<Domain> domains;
    vector<string> from, to;
    map<string, int> case_pins, case_ports;
    vector<pair<string, double>> overrides,output_overrides;
    double gate_margin[2][2]={};
    bool no_pi_hold, no_macro_hold, budget;
    string electrical = "edge";
    bool graph_slew=true, dense=false, share_clock=true, record=false;
    string reverse="auto";
    double data_slew=0.;
    set<string> trace_pins;
    mutable py::list trace;
    string objective;
    map<string,double> added_load;
    map<int,double> shifts;
    double pi, out_req, unc[2], slew, load, budgets[3];
    explicit Config(py::dict d) {
        if(d.contains("record_predecessors")) record=d["record_predecessors"].cast<bool>();
        if(d.contains("reverse")) reverse=d["reverse"].cast<string>();
        if (d.contains("objective")) objective=d["objective"].cast<string>();
        if (d.contains("load_delta")) added_load=d["load_delta"].cast<map<string,double>>();
        if (d.contains("arc_delta")) shifts=d["arc_delta"].cast<map<int,double>>();
        if (d.contains("trace_pins")) trace_pins = d["trace_pins"].cast<set<string>>();
        if(d.contains("share_clock")) share_clock=d["share_clock"].cast<bool>();
        if (d.contains("graph_slew")) graph_slew=d["graph_slew"].cast<bool>();
        if (d.contains("electrical")) electrical = d["electrical"].cast<string>();
        for (auto [p, t, io] : d["domains"].cast<vector<tuple<string, double, bool>>>())
            domains.push_back({p, t, io, d["waveforms"].cast<map<string, double>>().at(p)});
        from = d["false_from"].cast<vector<string>>();
        to = d["false_to"].cast<vector<string>>();
        for (auto [p, v] : d["case_pins"].cast<vector<pair<string, int>>>())
            case_pins[p] = v;
        for (auto [p, v] : d["case_ports"].cast<vector<pair<string, int>>>())
            case_ports[p] = v;
        overrides = d["input_overrides"].cast<vector<pair<string, double>>>();
        if(d.contains("output_overrides")) output_overrides=d["output_overrides"].cast<vector<pair<string,double>>>();
        for(auto& args:d["gating_edges"].cast<vector<vector<string>>>()) {
            bool rise=find(args.begin(),args.end(),"-rise")!=args.end();
            bool fall=find(args.begin(),args.end(),"-fall")!=args.end();
            for(size_t i=0;i+1<args.size();i++) if(args[i]=="-hold" || args[i]=="-setup") {
                double margin=stod(args[i+1]);int h=args[i]=="-hold";
                if(rise || !fall) gate_margin[h][0]=margin;
                if(fall || !rise) gate_margin[h][1]=margin;
            }
        }
        no_pi_hold = d["no_input_hold"].cast<bool>();
        no_macro_hold = d["no_macro_hold"].cast<bool>();
        budget = py::len(d["max_delays"]) > 0;
        pi = d["input_arrival"].cast<double>();
        out_req = d["output_clock"].cast<double>() - d["output_delay"].cast<double>();
        auto u = d["uncertainty"].cast<py::dict>();
        unc[0] = u["setup"].cast<double>();
        unc[1] = u["hold"].cast<double>();
        slew = d["input_slew"].cast<double>();
        data_slew=d.contains("data_slew")?d["data_slew"].cast<double>():slew;
        if(d.contains("dense_gradients")) dense=d["dense_gradients"].cast<bool>();
        load = d["output_load"].cast<double>();
        auto b = d["budgets"].cast<vector<double>>();
        require(b.size()==3,"Expected three path budgets");
        copy(b.begin(), b.end(), budgets);
    }
};
bool contains(const vector<string> &names, View s) {
    return find(names.begin(), names.end(), s) != names.end();
}
struct Graph {
    const Tech &tech;
    const Config &cfg;
    string text;
    vector<Instance> inst;
    unordered_map<View, int> inst_map, port_map;
    vector<Port> ports;
    vector<Pin> pins;
    vector<Net> nets;
    vector<Arc> arcs;
    vector<double> shift;
    double arc_shift(int id) const { return shift.empty()?0.:shift[id]; }
    vector<Check> checks;
    vector<double> caps;
    double units, access;
    vector<int> level, fanout_offsets, fanout_arcs;
    array<pair<double, double>, 2> rc;
    Graph(const string &file, const Tech &lib, const Config &config, py::dict rc_input)
        : tech(lib), cfg(config) {
        access = rc_input.contains("pin_access") ? rc_input["pin_access"].cast<double>() : 0.;
        rc[0] = rc_input["signal"].cast<pair<double, double>>();
        rc[1] = rc_input["clock"].cast<pair<double, double>>();
        auto parse_start = Clock::now();
        ifstream f(file, ios::binary | ios::ate);
        require(bool(f), "Cannot read " + file);
        text.resize(f.tellg());
        f.seekg(0);
        f.read(text.data(), text.size());
        auto u = text.find("UNITS DISTANCE MICRONS ");
        require(u != string::npos, "Missing DEF units");
        units = stod(text.substr(u + string_view("UNITS DISTANCE MICRONS ").size(), 16));
        auto count=[&](const string& section) -> size_t {
            auto pos=text.find("\n"+section+" ");
            return pos==string::npos?0:strtoull(text.data()+pos+section.size()+2,nullptr,10);
        };
        size_t cells=count("COMPONENTS"),net_count=count("NETS");
        inst.reserve(cells);inst_map.reserve(cells);nets.reserve(net_count);pins.reserve(3*net_count);
        records(text, "COMPONENTS", [&](Tokens t) {
            auto n = t.pop(), m = t.pop();
            auto it = tech.index.find(string(m));
            if (it == tech.index.end())
                return; // Unconnected physical-only masters have no timing pins.
            auto loc = location(t, units);
            int mid = it->second;
            inst_map.emplace(n, inst.size());
            inst.push_back({n, mid, loc, vector<int>(tech.masters[mid].pins.size(), -1)});
        });
        records(text, "PINS", [&](Tokens t) {
            auto n = t.pop();
            auto row = t.s;
            if (row.find("USE POWER") != View::npos || row.find("USE GROUND") != View::npos)
                return;
            bool in = row.find("DIRECTION INPUT") != View::npos;
            require(in || row.find("DIRECTION OUTPUT") != View::npos, "Unsupported port " + string(n));
            port_map.emplace(n, ports.size());
            ports.push_back({n, in, location(t, units)});
        });
        records(text, "NETS", [&](Tokens t) {
            auto netname = t.pop();
            if (t.s.find("USE POWER") != View::npos || t.s.find("USE GROUND") != View::npos)
                return;
            Net n;
            n.name=netname;
            n.clock = t.s.find("USE CLOCK") != View::npos;
            int driver = -1;
            for (auto v = t.pop(); v == "("; v = t.pop()) {
                auto owner = t.pop(), pn = t.pop();
                if(t.pop()!=")") throw runtime_error("Invalid DEF connection "+string(netname));
                int i = pins.size();
                bool drives = false;
                Pin p{-1, -1, int(nets.size()), 0, 0};
                if (owner == "PIN") {
                    auto it = port_map.find(pn);
                    require(it != port_map.end(), "Unknown port " + string(pn));
                    auto &port = ports[it->second];
                    p.type = it->second;
                    p.x = port.p.x;
                    p.y = port.p.y;
                    port.pin = i;
                    drives = port.input;
                } else {
                    auto it = inst_map.find(owner);
                    if (it == inst_map.end())
                        throw runtime_error("Missing timing master for " + string(owner));
                    auto &cell = inst[it->second];
                    const auto &m = tech.masters[cell.master];
                    auto pi = m.bypin.find(string(pn));
                    if (pi == m.bypin.end())
                        throw runtime_error("Missing pin " + m.name + "/" + string(pn));
                    const auto &pt = m.pins[pi->second];
                    p.inst = it->second;
                    p.type = pi->second;
                    p.x = cell.p.x + (cell.p.flip_x ? pt.w - pt.x : pt.x);
                    p.y = cell.p.y + (cell.p.flip_y ? pt.h - pt.y : pt.y);
                    require(cell.pins[p.type] < 0, "Duplicate DEF connection");
                    cell.pins[p.type] = i;
                    drives = pt.output;
                }
                pins.push_back(p);
                if (drives) {
                    if (driver >= 0)
                        throw runtime_error("Multiple drivers " + string(netname));
                    driver = n.pins.size();
                }
                n.pins.push_back(i);
            }
            if (n.pins.empty())
                return;
            if (driver < 0)
                throw runtime_error("No driver on " + string(netname));
            rotate(n.pins.begin(), n.pins.begin() + driver, n.pins.begin() + driver + 1);
            nets.push_back(move(n));
        });
        profile.def += seconds(parse_start);
        make_arcs();
        clock_gates();
        if (!cfg.shifts.empty()) {
            shift.resize(arcs.size());
            for (auto [id,value] : cfg.shifts) {
                require(id>=0 && size_t(id)<arcs.size(),"RF arc index outside native graph");
                shift[id]=value;
            }
        }
        for (const auto& [name, delta] : cfg.added_load) {
            auto it=find_if(nets.begin(),nets.end(),[&](const Net& net){return net.name==name;});
            require(it!=nets.end(),"Unknown driver net "+name);
            size_t i=it-nets.begin(), count=nets.size();
            for(int lane=0;lane<4;lane++) {
                double& total=caps[lane*count+i];
                require(total+delta>=caps[(4+lane)*count+i],"Negative near-end capacitance on "+name);
                total+=delta;
            }
        }
        schedule();
    }
    string name(int id) const {
        const auto &p = pins[id];
        return p.inst < 0
                   ? string(ports[p.type].name)
                   : string(inst[p.inst].name) + "/" + tech.masters[inst[p.inst].master].pins[p.type].name;
    }
    const array<double, 10> &thresholds(int pin) const {
        int i = pins[pin].inst;
        return tech.masters[i < 0 ? 0 : inst[i].master].thresholds;
    }
    pair<double, double> receiver_scale(int s, int d) const {
        int k = d % 2 * 5;
        const auto &a = thresholds(s / 2);
        const auto &b = thresholds(d / 2);
        double span = a[k + 2] - a[k];
        return {(b[k + 2] - b[k]) * a[k + 3] / (span * b[k + 3]),
                (d % 2 ? -1. : 1.) * (b[k + 4] - a[k + 1]) / span};
    }
    void make_arcs();
    void schedule();
    void clock_gates();
};

void Graph::make_arcs() {
    auto rc_start = Clock::now();
    // Allocate disjoint edge ranges before computing independent net trees.
    vector<size_t> start(nets.size() + 1);
    for (size_t i = 0; i < nets.size(); i++)
        start[i + 1] = start[i] + 2 * (nets[i].pins.size() - 1);
    arcs.resize(start.back());
    const int count = nets.size();
    // Four lanes of each quantity: late rise/fall, then early rise/fall.
    // Store input admittance moments as total C, remote C and pi resistance.
    caps.resize(20ULL * count);
#pragma omp parallel for schedule(dynamic, 128)
    for (int ni = 0; ni < count; ni++) {
        const auto &net = nets[ni];
        const auto &terminals = net.pins;
        const int n = terminals.size();
        bool trunk = net.clock;
        vector<placement::Point> xy;
        for (int id : terminals) {
            const auto &pin = pins[id];
            xy.push_back({int(floor(pin.x * units + 1e-8)), int(floor(pin.y * units + 1e-8))});
            if (pin.inst >= 0 && tech.masters[inst[pin.inst].master].pins[pin.type].clock_input)
                trunk = false;
        }
        const auto &thresholds = this->thresholds(terminals[0]);
        for (int rf = 0; rf < 2; rf++)
            for (int k = 0; k < 4; k++)
                caps[(12 + rf * 4 + k) * count + ni] = thresholds[5 * rf + k];
        const auto [r, c] = rc[trunk];
        placement::Tree tree(move(xy));
        const int sz = tree.points.size();
        vector<int> parent(sz, -1), order{0};
        vector<double> len(sz);
        for (size_t pos = 0; pos < order.size(); pos++) {
            int a = order[pos];
            for (int b : tree.adjacent[a])
                if (b != parent[a]) {
                    parent[b] = a;
                    len[b] = placement::distance(tree.points[a], tree.points[b]) / units;
                    order.push_back(b);
                }
        }
        vector<array<double, 4>> charge(sz), delay(sz), second(sz), third(sz);
        for (int j = 0; j < n; j++) {
            const auto &pin = pins[terminals[j]];
            if (pin.inst < 0) {
                if (j)
                    charge[j].fill(cfg.load);
            } else {
                const auto &pt = tech.masters[inst[pin.inst].master].pins[pin.type];
                for (int l = 0; l < 4; l++)
                    charge[j][l] = pt.cap + pt.delta[l];
            }
        }
        auto pin_load = charge;
        charge[0].fill(0.);
        for (int j = 1; j < n; j++)
            for (int l = 0; l < 4; l++) {
                double q = pin_load[j][l], rc = access * q;
                second[j][l] = -rc * q;
                third[j][l] = rc * rc * q;
            }
        for (int v : order)
            if (v) {
                double half = .5 * c * len[v];
                for (int l = 0; l < 4; l++) {
                    charge[v][l] += half;
                    charge[parent[v]][l] += half;
                }
            }
        for (int k = int(order.size()) - 1; k > 0; k--) {
            int v = order[k], p = parent[v];
            double resistance = r * len[v];
            for (int l = 0; l < 4; l++) {
                double q = charge[v][l], rq = resistance * q;
                charge[p][l] += q;
                second[p][l] += second[v][l] - rq * q;
                third[p][l] += third[v][l] - 2 * rq * second[v][l] + rq * rq * q;
            }
        }
        for (int l = 0; l < 4; l++) {
            double q = charge[0][l], rq = access * q;
            double m2 = second[0][l] - rq * q, m3 = third[0][l] - 2 * rq * second[0][l] + rq * rq * q;
            delay[0][l] = rq;
            q += pin_load[0][l];
            caps[l * count + ni] = q;
            if (m2 < 0 && m3 > 0) {
                caps[(4 + l) * count + ni] = min(q, m2 * m2 / m3);
                caps[(8 + l) * count + ni] = -m3 * m3 / (m2 * m2 * m2);
            }
        }
        for (int v : order)
            if (v)
                for (int l = 0; l < 4; l++)
                    delay[v][l] = delay[parent[v]][l] + r * len[v] * charge[v][l];
        for (int j = 1; j < n; j++)
            for (int rf = 0; rf < 2; rf++)
                arcs[start[ni] + 2 * (j - 1) + rf] = {2 * terminals[0] + rf,
                                                      2 * terminals[j] + rf,
                                                      -1,
                                                      -1,
                                                      ni,
                                                      false,
                                                      delay[j][rf] + access * pin_load[j][rf],
                                                      delay[j][2 + rf] + access * pin_load[j][2 + rf]};
    }
    profile.rc += seconds(rc_start);
    vector<int8_t> net_logic(nets.size(),-1);
    for(size_t i=0;i<nets.size();i++) {
        const auto& driver=pins[nets[i].pins.front()];
        if(driver.inst<0) {
            auto it=cfg.case_ports.find(string(ports[driver.type].name));
            if(it!=cfg.case_ports.end()) net_logic[i]=it->second;
        } else net_logic[i]=tech.masters[inst[driver.inst].master].pins[driver.type].constant;
    }
    // Propagate only proven Boolean constants. Revisit a cell when an input becomes known.
    vector<int> queue;
    vector<uint8_t> touched(inst.size(),0),pending(inst.size(),0);
    auto enqueue=[&](int i) {
        if(i>=0 && !pending[i]) {pending[i]=1;touched[i]=1;queue.push_back(i);}
    };
    auto fanout=[&](int n) {
        const auto& pp=nets[n].pins;
        for(size_t j=1;j<pp.size();j++) enqueue(pins[pp[j]].inst);
    };
    for(int n=0;n<int(nets.size());n++) if(net_logic[n]>=0) fanout(n);
    auto logic_at=[&](int i,int p) ->int {
        const auto& c=inst[i];
        if(!cfg.case_pins.empty()) {
            auto it=cfg.case_pins.find(tech.masters[c.master].pins[p].name);
            if(it!=cfg.case_pins.end()) return it->second;
        }
        return c.pins[p]<0?-1:net_logic[pins[c.pins[p]].net];
    };
    if(!cfg.case_pins.empty()) for(int i=0;i<int(inst.size());i++) {
        const auto& m=tech.masters[inst[i].master];
        for(const auto& p:m.pins) if(cfg.case_pins.count(p.name)) {enqueue(i);break;}
    }
    for(size_t q=0;q<queue.size();q++) {
        int i=queue[q];pending[i]=0;const auto& cell=inst[i];const auto& m=tech.masters[cell.master];
        for(int p=0;p<int(cell.pins.size());p++) {
            int f=m.pins[p].function;
            if(f<0 || cell.pins[p]<0) continue;
            int n=pins[cell.pins[p]].net;if(net_logic[n]>=0) continue;
            int v=m.functions[f].evaluate([&](int id){return logic_at(i,id);});
            if(v>=0) {net_logic[n]=v;fanout(n);enqueue(i);}
        }
    }
    vector<size_t> cell_start(inst.size() + 1), check_start(inst.size() + 1);
    for (size_t i = 0; i < inst.size(); i++) {
        const auto &m = tech.masters[inst[i].master];
        cell_start[i + 1] = cell_start[i] + m.arcs.size();
        check_start[i + 1] = check_start[i] + m.checks.size();
    }
    size_t offset = arcs.size();
    arcs.resize(offset + cell_start.back());
    checks.resize(check_start.back());
#pragma omp parallel for schedule(static)
    for (int i = 0; i < int(inst.size()); i++) {
        const auto &cell = inst[i];
        const auto &m = tech.masters[cell.master];
        size_t ai = offset + cell_start[i], ci = check_start[i];
        vector<int8_t> enabled;
        if(!m.conditions.empty()) {
            auto logic=[&](int id) -> int {
                if(!cfg.case_pins.empty()) {
                    auto it=cfg.case_pins.find(m.pins[id].name);
                    if(it!=cfg.case_pins.end()) return it->second;
                }
                return cell.pins[id]<0?-1:net_logic[pins[cell.pins[id]].net];
            };
            for(const auto& cond:m.conditions) enabled.push_back(cond.evaluate(logic)!=0);
        }
        // For a known side input, compare output cofactors over the remaining inputs.
        // Sequential/internal symbols evaluate to unknown and stay conservative.
        map<pair<int,int>,bool> blocked;
        if(touched[i]) for(const auto& a:m.arcs) {
            auto key=make_pair(a.a,a.b);
            int f=m.pins[a.b].function;
            if(a.launch || f<0 || blocked.count(key)) continue;
            const auto& fn=m.functions[f];
            if(find(fn.code.begin(),fn.code.end(),a.a)==fn.code.end()) continue;
            bool known=false;vector<int> unknown;
            for(int id:fn.code) if(id>=0 && id!=a.a) {
                if(logic_at(i,id)>=0) known=true;
                else if(find(unknown.begin(),unknown.end(),id)==unknown.end()) unknown.push_back(id);
            }
            if(!known || unknown.size()>8) continue;
            bool insensitive=true;
            for(unsigned word=0;word<(1u<<unknown.size()) && insensitive;word++) {
                auto cofactor=[&](int source){return fn.evaluate([&](int id)->int {
                    if(id==a.a) return source;
                    auto pos=find(unknown.begin(),unknown.end(),id);
                    return pos==unknown.end()?logic_at(i,id):int(word>>(pos-unknown.begin())&1);
                });};
                int lo=cofactor(0),hi=cofactor(1);
                insensitive=lo>=0 && lo==hi;
            }
            blocked[key]=insensitive;
        }
        for (auto a : m.arcs) {
            int s = cell.pins[a.a], d = cell.pins[a.b];
            if (s < 0 || d < 0 || (a.enable >= 0 && !enabled[a.enable]) ||
                cfg.case_pins.count(m.pins[a.a].name)) {
                arcs[ai++].s = -1;
                continue;
            }
            arcs[ai++] = {2 * s + a.fr, 2 * d + a.to, a.t, a.st, pins[d].net, bool(a.launch), 0.,0.,false,m.latch && !a.launch};
            if(touched[i] && !a.launch) {
                auto it=blocked.find({a.a,a.b});
                arcs[ai-1].constant_mask=logic_at(i,a.a)>=0 || (it!=blocked.end() && it->second);
            }
        }
        for (auto h : m.checks) {
            int s = cell.pins[h.ck], d = cell.pins[h.d];
            const auto &pin = m.pins[h.d].name;
            if (s < 0 || d < 0 || (h.enable >= 0 && !enabled[h.enable]) ||
                (contains(cfg.to, "@pin/" + pin) || ((!m.checks.empty() && !m.latch) && contains(cfg.to,"@regpin/"+pin))) || cfg.case_pins.count(pin) ||
                (h.hold && cfg.no_macro_hold && m.name.rfind("ht_asap7_", 0) == 0)) {
                checks[ci++].pin = -1;
                continue;
            }
            checks[ci++] = {2 * d + h.to, 2 * s + h.fr, h.hold, h.t};
        }
    }
    arcs.erase(remove_if(arcs.begin() + offset, arcs.end(), [](const Arc &a) { return a.s < 0; }),
               arcs.end());
    checks.erase(remove_if(checks.begin(), checks.end(), [](const Check &c) { return c.pin < 0; }),
                 checks.end());
}

void Graph::clock_gates() {
    // An AND/OR in the CTS network propagates its clock input. The other
    // inputs end at clock-gating checks and must not launch the clock tree.
    set<pair<int, int>> enable_arcs;
    for (auto &cell : inst) {
        const auto &m = tech.masters[cell.master];
        int clk = -1, out = -1;
        for (int id : cell.pins)
            if (id >= 0 && nets[pins[id].net].clock) {
                if (m.pins[pins[id].type].output)
                    out = id;
                else if (clk == -1)
                    clk = id;
                else
                    clk = -2;
            }
        if (clk < 0 || out < 0)
            continue;
        int active = m.pins[pins[out].type].gate;
        if (active < 0)
            continue;
        for (int id : cell.pins)
            if (id >= 0 && id != clk && id != out && !m.pins[pins[id].type].output) {
                enable_arcs.emplace(id, out);
                for (int h = 0; h < 2; h++)
                    for (int rf = 0; rf < 2; rf++)
                        checks.push_back({2 * id + rf, 2 * clk + (active ? h : 1 - h), h, -1});
            }
    }
    if(!enable_arcs.empty()) {
        // Keep the original timing arc ordinals. Enable-to-clock arcs take
        // part in graph delay calculation, while timing paths end at the enable.
        vector<Arc> controls;
        arcs.erase(remove_if(arcs.begin(),arcs.end(),[&](const Arc& a) {
            if(a.t<0 || !nets[a.net].clock || !enable_arcs.count({a.s/2,a.d/2})) return false;
            controls.push_back(a);controls.back().electrical_only=true;return true;
        }),arcs.end());
        arcs.insert(arcs.end(),controls.begin(),controls.end());
    }
}

void Graph::schedule() {
    int n = pins.size();
    vector<int> degree(n); auto& offs=fanout_offsets; offs.resize(n+1);
    for (auto &a : arcs) {
        if(!a.electrical_only) degree[a.d / 2]++;
        offs[a.s / 2 + 1]++;
    }
    partial_sum(offs.begin(), offs.end(), offs.begin());
    vector<int> cursor = offs, q;
    fanout_arcs.resize(arcs.size());
    for(int e=0;e<int(arcs.size());++e) fanout_arcs[cursor[arcs[e].s / 2]++]=e;
    level.assign(n, 0);
    q.reserve(n);
    for (int i = 0; i < n; i++)
        if (!degree[i])
            q.push_back(i);
    for (size_t i = 0; i < q.size(); i++) {
        int s = q[i];
        for (int j = offs[s]; j < offs[s + 1]; j++) {
            const Arc& arc=arcs[fanout_arcs[j]];if(arc.electrical_only) continue;
            int d=arc.d/2;
            level[d] = max(level[d], level[s] + 1);
            if (--degree[d] == 0)
                q.push_back(d);
        }
    }
    require(int(q.size()) == n, "Combinational cycle affects " + to_string(n - q.size()) + " pins");
}

// Pack fanin by topological level. One CUDA thread owns a destination and lane.
struct Schedule {
    vector<I> nodes, row;
    vector<int> levels, order, slot, dst,launch_rf,clock_leaf;
    explicit Schedule(const Graph &g) {
        int n = 2 * g.pins.size();
        vector<int> degree(n);
        for (const auto &a : g.arcs)
            degree[a.d]++;
        levels.resize(2 + *max_element(g.level.begin(), g.level.end()));
        for (int i = 0; i < n; i++)
            if (degree[i])
                levels[1 + g.level[i / 2]]++;
        partial_sum(levels.begin(), levels.end(), levels.begin());
        vector<int> cursor = levels;
        nodes.resize(2 * levels.back());
        row.resize(levels.back() + 1);
        slot.assign(n,-1);
        for (int i = 0; i < n; i++)
            if (degree[i]) {
                int k = cursor[g.level[i / 2]]++;
                slot[i] = k;
                nodes[2 * k] = i;
                row[k + 1] = degree[i];
            }
        partial_sum(row.begin(), row.end(), row.begin());
        vector<int> fill(row.begin(), row.end());
        order.resize(row.back());
        for (int e = 0; e < int(g.arcs.size()); e++)
            order[fill[slot[g.arcs[e].d]]++] = e;
        dst.resize(order.size());
        for (size_t j=0;j<order.size();j++) dst[j]=g.arcs[order[j]].d;
        for(const auto& a:g.arcs) if(a.launch) launch_rf.push_back(a.s);
        sort(launch_rf.begin(),launch_rf.end());
        launch_rf.erase(unique(launch_rf.begin(),launch_rf.end()),launch_rf.end());
        clock_leaf=launch_rf;for(const auto& c:g.checks) clock_leaf.push_back(c.ck);
        sort(clock_leaf.begin(),clock_leaf.end());
        clock_leaf.erase(unique(clock_leaf.begin(),clock_leaf.end()),clock_leaf.end());
    }
};

// Electrical slew crosses enable-to-clock arcs. Latch D->Q delay is evaluated
// after slew propagation, as its D pin may be deeper than the clock network.
struct ElectricOrder {
    vector<int> rank,levels,slots,edge_offsets;
    vector<I> edges,latch_edges;
    unique_ptr<GPU<int>> dev_slots;
    unique_ptr<GPU<I>> dev_edges,dev_latch;
    unique_ptr<GPU<unsigned char>> skip;
    ElectricOrder()=default;
    ElectricOrder(const Graph& g,const Schedule& s) {
        const int n=g.pins.size();
        vector<int> degree(n),queue;rank.resize(n);
        for(auto& a:g.arcs) if(!a.latch_data) degree[a.d/2]++;
        for(int i=0;i<n;i++) if(!degree[i]) queue.push_back(i);
        for(size_t i=0;i<queue.size();i++) {
            int v=queue[i];
            for(int j=g.fanout_offsets[v];j<g.fanout_offsets[v+1];j++) {
                const auto& a=g.arcs[g.fanout_arcs[j]];if(a.latch_data) continue;
                int d=a.d/2;rank[d]=max(rank[d],rank[v]+1);if(--degree[d]==0) queue.push_back(d);
            }
        }
        require(int(queue.size())==n,"Combinational cycle in electrical slew graph");
        vector<unsigned char> mask(s.order.size());
        for(size_t j=0;j<s.order.size();j++) mask[j]=g.arcs[s.order[j]].latch_data;
        skip=make_unique<GPU<unsigned char>>(mask);
        vector<int> all(s.nodes.size()/2);iota(all.begin(),all.end(),0);
        build(g,s,rank,all);
    }
    void build(const Graph& g,const Schedule& s,const vector<int>& ranks,const vector<int>& source) {
        int max_level=0;for(int k:source) max_level=max(max_level,ranks[s.nodes[2*k]/2]);
        levels.assign(max_level+2,0);slots.resize(source.size());
        for(int k:source) levels[1+ranks[s.nodes[2*k]/2]]++;
        partial_sum(levels.begin(),levels.end(),levels.begin());
        auto cursor=levels;
        for(int k:source) slots[cursor[ranks[s.nodes[2*k]/2]]++]=k;
        edge_offsets.resize(levels.size());edges.reserve(source.size()*2);
        for(size_t l=0;l+1<levels.size();l++) {
            edge_offsets[l]=edges.size();
            for(int b=levels[l];b<levels[l+1];b++) {
                int k=slots[b];
                for(I j=s.row[k];j<s.row[k+1];j++)
                    (g.arcs[s.order[j]].latch_data?latch_edges:edges).push_back(j);
            }
        }
        edge_offsets.back()=edges.size();
        dev_slots=make_unique<GPU<int>>(slots);dev_edges=make_unique<GPU<I>>(edges);
        dev_latch=make_unique<GPU<I>>(latch_edges);
    }
};

struct Bank {
    int nx = 0, ny = 0;
    vector<double> x, y, z;
    vector<I> sizes;
    explicit Bank(const Tech &tech) {
        for (auto &t : tech.tables) {
            nx = max(nx, int(t.x.size()));
            ny = max(ny, int(t.y.size()));
        }
        size_t count = tech.tables.size();
        x.resize(count * nx);
        y.resize(count * ny);
        z.resize(count * nx * ny);
        for (size_t i = 0; i < count; i++) {
            auto &t = tech.tables[i];
            copy(t.x.begin(), t.x.end(), x.begin() + i * nx);
            copy(t.y.begin(), t.y.end(), y.begin() + i * ny);
            for (size_t j = 0; j < t.x.size(); j++)
                copy_n(t.z.begin() + j * t.y.size(), t.y.size(), z.begin() + (i * nx + j) * ny);
            sizes.push_back(t.x.size() - 2);
            sizes.push_back(t.y.size() - 2);
        }
    }
};

extern "C" int dsta_gather_samples(int,const I*,const void*,rcmodel::Result*);
extern "C" int dsta_gather_checks(int,int,const int*,const double*,const double*,const double*,const double*,double*);
struct Clocks {
    struct Sample {

        double at[2] = {}, slew[2] = {};
        rcmodel::Drive wave[2]{};
        int arrival_parent[2]={-1,-1}, slew_parent[2]={-1,-1};
    };
    vector<int> id, index;
    vector<char> reachable;
    vector<I> paths;
    vector<Sample> samples;
    vector<int> cone,offsets;
    vector<I> edge_ids;
    unique_ptr<GPU<I>> device_edges;
    unique_ptr<GPU<int>> device_cone;
    bool shared=false,ready=false;
    int depth = 1;
    const Sample &time(int v) const { return samples.at(index[v]); }
    Clocks(const Graph &g, const Schedule &sched, int root)
        : id(2 * g.pins.size()), index(id.size(), -1), reachable(id.size()) {
        vector<int> parent(id.size(), -1);cone.push_back(root);
        shared=g.cfg.share_clock && g.cfg.graph_slew && g.cfg.electrical=="edge";
        reachable[root]=true;
        for(size_t i=0;i<cone.size();i++) {
            int v=cone[i], pin=v/2;
            for(int j=g.fanout_offsets[pin];j<g.fanout_offsets[pin+1];j++) {
                const auto& a=g.arcs[g.fanout_arcs[j]];
                if(a.s!=v || a.launch || a.electrical_only || a.constant_mask || reachable[a.d]) continue;
                reachable[a.d]=true;
                cone.push_back(a.d);
            }
        }
        for(int v:cone) reachable[v]=false;
        cone.erase(cone.begin());
        sort(cone.begin(),cone.end(),[&](int a,int b){return sched.slot[a]<sched.slot[b];});
        reachable[root] = true;
        index[root] = 0;
        samples.emplace_back();
        samples[0].slew[0] = samples[0].slew[1] = g.cfg.slew;
        for (int v:cone) {
            int i=sched.slot[v], p=-1;
            if(shared) offsets.push_back(edge_ids.size());
            Sample result{{-INFINITY, INFINITY}, {-INFINITY, INFINITY}};
            for (I j = sched.row[i]; j < sched.row[i + 1]; j++) {
                const Arc &a = g.arcs[sched.order[j]];
                if (a.launch || a.electrical_only || a.constant_mask || !reachable[a.s])
                    continue;
                if (p != a.s)
                    p = p == -1 ? a.s : -2;
                if(shared) {edge_ids.push_back(j);continue;}
                const auto &source = time(a.s);
                for (int h = 0; h < 2; h++) {
                    double tr = source.slew[h], cap = g.caps[(2 * h + v % 2) * g.nets.size() + a.net];
                    int lane = (2 * h + v % 2) * g.nets.size() + a.net, count = g.nets.size(), rf = v % 2;
                    const double *th = g.thresholds((a.t >= 0 ? a.d : a.s) / 2).data() + 5 * rf;
                    rcmodel::Result result_arc;
                    rcmodel::Drive driver{};
                    if (a.t >= 0) {
                        auto lookup = [&](double c) {
                            return rcmodel::Result{g.tech.tables[a.t].value(tr, c),
                                                   max(0., g.tech.tables[a.st].value(tr, c))};
                        };
                        result_arc =
                            rcmodel::cell(lookup, cap, g.caps[4 * count + lane], g.caps[8 * count + lane],
                                          th[0], th[1], th[2], th[3], driver);
                    } else {
                        result_arc = rcmodel::wire(tr, h ? a.early_wire : a.wire, th[0], th[1], th[2], th[3],
                                                   g.pins[a.s / 2].inst < 0, source.wave[h]);
                        auto [scale, shift] = g.receiver_scale(a.s, a.d);
                        result_arc.delay += shift * result_arc.slew;
                        result_arc.slew *= scale;
                    }
                    double dt = result_arc.delay, st = result_arc.slew;
                    double arrival = source.at[h] + dt + g.arc_shift(sched.order[j]);
                    if(h ? arrival<result.at[h] : arrival>result.at[h]) result.arrival_parent[h]=sched.order[j];
                    result.at[h] = h ? min(result.at[h], arrival) : max(result.at[h], arrival);
                    if (h ? st < result.slew[h] : st > result.slew[h]) {
                        result.slew[h] = st;
                        result.wave[h] = driver;
                        result.slew_parent[h]=sched.order[j];
                    }
                }
            }
            if (p != -1) {
                reachable[v] = true;
                parent[v] = p;
                index[v] = samples.size();
                samples.push_back(result);
            }
        }
        if(shared) {
            offsets.push_back(edge_ids.size());
            device_edges=make_unique<GPU<I>>(edge_ids);device_cone=make_unique<GPU<int>>(cone);
        }
        vector<vector<int>> chains(1);
        for (int v : sched.clock_leaf) {
            if (!reachable[v])
                continue;
            vector<int> path;
            for (int p = v; p >= 0; p = parent[p])
                path.push_back(p);
            if (path.back() != root)
                continue;
            reverse(path.begin(), path.end());
            id[v] = chains.size();
            depth = max(depth, int(path.size()));
            chains.push_back(move(path));
        }
        paths.assign(chains.size() * depth, -1);
        for (size_t i = 0; i < chains.size(); i++)
            copy(chains[i].begin(), chains[i].end(), paths.begin() + i * depth);
    }
    void update(const Graph& g,const Schedule& s,const void* samples_gpu,const double* ls,const double* es) {
        if(!shared || ready) return;
        GPU<rcmodel::Result> selected(2*edge_ids.size());
        cu(cudaError_t(dsta_gather_samples(edge_ids.size(),device_edges->p,samples_gpu,selected.p)));
        auto arcs=selected.get();
        GPU<double> packed(4*cone.size());
        cu(cudaError_t(dsta_gather_checks(cone.size(),1,device_cone->p,ls,es,ls,es,packed.p)));
        auto slew=packed.get();
        for(size_t i=0;i<cone.size();i++) {
            int v=cone[i];Sample& dest=samples[index[v]];
            for(int h=0;h<2;h++) {
                dest.slew[h]=slew[4*i+2+h];
                dest.at[h]=h?INFINITY:-INFINITY;dest.arrival_parent[h]=-1;
                for(int j=offsets[i];j<offsets[i+1];j++) {
                    int e=s.order[edge_ids[j]];
                    if(!isfinite(arcs[2*j+h].slew)) continue;
                    double x=time(g.arcs[e].s).at[h]+arcs[2*j+h].delay+g.arc_shift(e);
                    if(h ? x<dest.at[h]:x>dest.at[h]) {dest.at[h]=x;dest.arrival_parent[h]=e;}
                }
            }
        }
        ready=true;
    }

};

extern "C" int dsta_sample_values(size_t,const void*,rcmodel::Result*);
#include "native_adjoint.hpp"

extern "C" int dsta_choose_record(int,int,int,int,int,int,const I*,const I*,const I*,const I*,
                                 const double*,const double*,const double*,double*,int2*);
extern "C" int dsta_choose_phases(int,int,int,int,int,int,const I*,const I*,const I*,const I*,
             const double*,const double*,const double*,double*,int2*,int,const I*,const double*,const double*);
extern "C" int dsta_gather_checks(int,int,const int*,const double*,const double*,const double*,const double*,double*);

extern "C" int dsta_gather_state(int,int,int,const int*,const I*,const double*,const double*,const double*,const double*,
                                const I*,const I*,const double*,const double*,const int*,double*);
extern "C" int dsta_gather_samples(int,const I*,const void*,rcmodel::Result*);
struct Arrivals {
    int width;
    GPU<double> late,early,le,ee;
    GPU<I> lt,et;
    unique_ptr<GPU<int>> pred;
    Arrivals(int k,const vector<double>& la,const vector<double>& ea,bool record):width(k),late(la),early(ea),
        le(vector<double>(ea.size()*(k-1),-INFINITY)),ee(vector<double>(ea.size()*(k-1),INFINITY)),
        lt(ea.size()*k),et(ea.size()*k) {
        lt.zero();et.zero();
        if(record) {
            pred=make_unique<GPU<int>>(2*ea.size()*(k+2));
            cu(cudaMemset(pred->p,0xff,pred->n*sizeof(int)));
        }
    }
};
struct EndpointIndex {
    vector<int> pos,ids,pins,score_index;
    unique_ptr<GPU<int>> device_ids;
    explicit EndpointIndex(const Graph& g):pos(2*g.pins.size(),-1),score_index(g.pins.size(),-1) {
        auto include=[&](int v){if(pos[v]<0){pos[v]=ids.size();ids.push_back(v);}};
        for(auto& c:g.checks) include(c.pin);
        for(auto& p:g.ports) if(!p.input && p.pin>=0) {include(2*p.pin);include(2*p.pin+1);}
        for(int i=0;i<int(g.pins.size());i++) if(pos[2*i]>=0 || pos[2*i+1]>=0) {score_index[i]=pins.size();pins.push_back(i);}
        device_ids=make_unique<GPU<int>>(ids);
    }
};
struct DirtyCone {
    vector<int> slots,level,edge_level;
    unique_ptr<GPU<int>> device_slots;
    unique_ptr<GPU<I>> device_edges;
    bool sparse=false;
    void build(const Graph& g,const Schedule& s,vector<int>& roots,bool electrical) {
        sparse=false;
        vector<char> seen(roots.empty()?0:g.pins.size());
        vector<int> queue;
        for(int pin:roots) if(!seen[pin]) {queue.push_back(pin);seen[pin]=true;}
        slots.clear();size_t edges=0;
        for(size_t i=0;i<queue.size();++i) {
            int pin=queue[i];
            for(int rf=0;rf<2;rf++) {
                int k=s.slot[2*pin+rf]; if(k<0) continue;
                slots.push_back(k);edges+=s.row[k+1]-s.row[k];
            }
            if(edges>s.order.size()/3) return;
            for(int j=g.fanout_offsets[pin];j<g.fanout_offsets[pin+1];j++) {
                int d=g.arcs[g.fanout_arcs[j]].d/2;
                if(!seen[d]) {seen[d]=true;queue.push_back(d);}
            }
        }
        sort(slots.begin(),slots.end());
        vector<I> edge_ids;
        if(electrical) edge_ids.reserve(edges);
        level.resize(s.levels.size());edge_level.resize(level.size());
        size_t i=0;
        for(size_t l=0;l<level.size();l++) {
            while(i<slots.size() && slots[i]<s.levels[l]) {
                int k=slots[i++];
                if(electrical) for(I j=s.row[k];j<s.row[k+1];j++) edge_ids.push_back(j);
            }
            level[l]=i;edge_level[l]=edge_ids.size();
        }
        device_edges=make_unique<GPU<I>>(edge_ids);
        device_slots=make_unique<GPU<int>>(slots);
        sparse=true;
    }
};
struct PackedPhase {
    unique_ptr<Arrivals> saved;
    PhaseTape host;
    bool host_valid=false;
    GPU<I> paths;
    unique_ptr<GPU<I>> opposite_paths;
    unique_ptr<GPU<double>> launch_spread, capture_spread;
    bool cross_capture[2]={};
    unique_ptr<GPU<EndpointOp>> ops[2];
    vector<int> selected[2];
    unique_ptr<GPU<I>> data[2],capture[2];
    GPU<I> edges;
    GPU<double> wire;
    PackedPhase(const Graph& g,const Schedule& s,const Clocks& clock):
        paths(clock.paths),edges(6*s.order.size()),wire(4*s.order.size()) {
    vector<I> packed(6 * s.order.size());
    vector<double> wires(4 * s.order.size());
#pragma omp parallel for schedule(static)
    for (int j = 0; j < int(s.order.size()); j++) {
        const auto &a = g.arcs[s.order[j]];
        I *p = &packed[6 * j];
        p[0] = a.s;
        p[1] = a.net;
        p[2] = a.t;
        p[3] = a.st;
        p[4] = a.launch ? (clock.id[a.s] ? clock.id[a.s] : -1) : (g.pins[a.s / 2].inst < 0 ? -2 : 0);
        if(a.electrical_only || a.constant_mask) p[4]=INT64_MIN;
        p[5] = s.order[j];
        wires[4 * j] = a.wire;
        wires[4 * j + 1] = a.early_wire;
        if (a.t < 0) {
            auto [scale, shift] = g.receiver_scale(a.s, a.d);
            wires[4 * j + 2] = scale;
            wires[4 * j + 3] = shift;
        }
    }

    edges.put(packed);
    vector<I>().swap(packed);
    wire.put(wires);
    vector<double>().swap(wires);
    }
};
struct ArcSample {rcmodel::Result value; rcmodel::Drive drive;};
struct ElectricalCache {
    unique_ptr<ElectricOrder> order;
    unique_ptr<GPU<ArcSample>> samples;
    unique_ptr<GPU<int>> parent;
    unique_ptr<GPU<LocalPartial>> partial;
    unique_ptr<GPU<int>> partial_slots,partial_used;
    shared_ptr<vector<int>> host_parent;
    unique_ptr<GPU<double>> sl[2];
    unique_ptr<GPU<rcmodel::Drive>> wave[2];
    shared_ptr<vector<rcmodel::Result>> host_values;
    bool valid=false;
    void invalidate() { valid=false; }
};
void analyze(const Graph &g, const Schedule &s, const Domain &dom, int phase, Clocks &clock,
             Clocks &opposite, int K, const Bank &bank, GPU<double> &xs, GPU<double> &ys,
             GPU<double> &zs, GPU<I> &sizes, GPU<double> &caps, GPU<double> &external, GPU<I> &nodes,
             GPU<I> &row, vector<double> (&slack)[2], PhaseTape* tape, vector<Choice> (&choices)[2], int ti, PackedPhase& phase_data, ElectricalCache& cache,
             GPU<int>& dst,const EndpointIndex& endpoints,const DirtyCone& cone,bool session,GPU<double>& shifts,double* device_slack) {
    const auto &cfg = g.cfg;
    int n = 2 * g.pins.size(), cols = cfg.budget ? 3 : 1;
    int root = 2 * g.ports.at(g.port_map.at(dom.port)).pin + phase;
    auto& path=phase_data.paths;
    auto& edges=phase_data.edges; auto& wire=phase_data.wire;

    bool parallel=cfg.electrical!="node", reuse=cfg.graph_slew && parallel && cache.valid;
    bool saved=session && phase_data.saved && phase_data.saved->width==K;
    bool sparse=saved && cone.sparse;
    vector<double> la,ea,ls,es;
    if(!saved || !cache.sl[0] || !cfg.graph_slew) {
    la.assign(size_t(n)*cols,-INFINITY);ea.assign(n,INFINITY);ls.resize(n);es.resize(n);
    if (cfg.graph_slew) {
        fill(ls.begin(),ls.end(),NAN); fill(es.begin(),es.end(),NAN);
        for(const auto& p:g.ports) if(p.input && p.pin>=0 && !cfg.case_ports.count(string(p.name))) {
            bool is_clock=any_of(cfg.domains.begin(),cfg.domains.end(),[&](const Domain& d){return d.port==p.name;});
            for(int rf=0;rf<2;rf++) ls[2*p.pin+rf]=es[2*p.pin+rf]=is_clock?cfg.slew:cfg.data_slew;
        }
    }
    la[root * cols] = ea[root] = 0.;
    ls[root] = es[root] = cfg.slew;
    if (cfg.budget)
        la[cols * root + 2] = 0.;
    for (const auto &p : g.ports) {
        if (phase || !p.input || p.pin < 0 || !dom.io || contains(cfg.from, p.name) ||
            cfg.case_ports.count(string(p.name)))
            continue;
        if (any_of(cfg.domains.begin(), cfg.domains.end(), [&](const Domain &d) { return d.port == p.name; }))
            continue;
        double at = cfg.pi;
        for (const auto &o : cfg.overrides) {
            istringstream patterns(o.first);
            string pat;
            while (patterns >> pat)
                if (!fnmatch(pat.c_str(), string(p.name).c_str(), 0))
                    at = o.second;
        }
        for (int rf = 0; rf < 2; rf++) {
            int v = 2 * p.pin + rf;
            la[cols * v + int(cfg.budget)] = cfg.budget ? 0. : at;
            ls[v] = es[v] = cfg.data_slew;
            if (!cfg.budget && !cfg.no_pi_hold)
                ea[v] = at;
        }
    }
    if(!cache.sl[0] || !cfg.graph_slew) {
        cache.sl[0]=make_unique<GPU<double>>(ls);cache.sl[1]=make_unique<GPU<double>>(es);
        for(auto& w:cache.wave) w=make_unique<GPU<rcmodel::Drive>>(n);
    }
    }
    unique_ptr<Arrivals> temporary;
    auto& storage=(session || tape)?phase_data.saved:temporary;
    if(!saved) storage=make_unique<Arrivals>(K,la,ea,cfg.record);
    auto &late=storage->late,&early=storage->early,&le=storage->le,&ee=storage->ee;
    auto &ltag=storage->lt,&etag=storage->et;
    auto &late_sl=*cache.sl[0],&early_sl=*cache.sl[1];
    auto &late_wave=*cache.wave[0],&early_wave=*cache.wave[1];
    if(!cache.samples) cache.samples=make_unique<GPU<ArcSample>>(parallel?2*s.order.size():0);
    if((session || tape) && !cache.parent) {
        cache.parent=make_unique<GPU<int>>(size_t(2)*n);
        cu(cudaMemset(cache.parent->p,0xff,size_t(2)*n*sizeof(int)));
    }
    auto& electrical=*cache.samples;
    double wave_copies=profile.transfers();
    auto wave_start = boundary();
    bool independent=bool(cache.order) && cfg.graph_slew && parallel;
    if(independent && !reuse) {
        ElectricOrder local;
        if(sparse) local.build(g,s,cache.order->rank,cone.slots);
        const auto& order=sparse?local:*cache.order;
        ElectricView ev{edges.p,wire.p,xs.p,ys.p,zs.p,sizes.p,caps.p,nodes.p,row.p,dst.p,
                        late_sl.p,early_sl.p,late_wave.p,early_wave.p,electrical.p,
                        cache.parent?cache.parent->p:nullptr,cache.order->skip->p,bank.nx,bank.ny,int(g.nets.size())};
        for(size_t l=0;l+1<order.levels.size();l++) {
            int k=order.levels[l],nslot=order.levels[l+1]-k,first=order.edge_offsets[l],nedges=order.edge_offsets[l+1]-first;
            if(nslot) cu(cudaError_t(dsta_electric_level(ev,nslot,order.dev_slots->p+k,nedges,nedges?order.dev_edges->p+first:nullptr)));
        }
        if(!order.latch_edges.empty()) cu(cudaError_t(dsta_electric_level(ev,0,nullptr,order.latch_edges.size(),order.dev_latch->p)));
    }
    for (size_t l = 0; l + 1 < s.levels.size(); l++) {
        const auto& levels=sparse?cone.level:s.levels;
        int k=levels[l],count=levels[l+1]-k;
        auto* slots=sparse && count ? cone.device_slots->p+k:nullptr;
        auto* edge_ids=sparse && count && !reuse ? cone.device_edges->p+cone.edge_level[l]:nullptr;
        int first=sparse?0:s.row[k];
        int edge_count=sparse?cone.edge_level[l+1]-cone.edge_level[l]:s.row[k+count]-first;
        if (!count)
            continue;
        cu(cudaError_t(dsta_forward_rc(count, bank.nx, bank.ny, 2 + int(cfg.budget) + (cfg.graph_slew && parallel ? 4 : 0) + ((reuse||independent)?8:0), g.nets.size(), K,
                                       nodes.p + (sparse?0:2*k), row.p + (sparse?0:k), edges.p, wire.p, xs.p, ys.p, zs.p, sizes.p,
                                       caps.p, external.p, shifts.p, nullptr, late.p, early.p, late_sl.p,
                                       early_sl.p, ltag.p, etag.p, nullptr, nullptr, le.p, ee.p, late_wave.p,
                                       early_wave.p, electrical.p, first, edge_count, dst.p, slots, edge_ids, sparse, cache.parent?cache.parent->p:nullptr,storage->pred?storage->pred->p:nullptr, nullptr)));
    }
    if (profile.enabled) { cu(cudaDeviceSynchronize()); profile.forward += seconds(wave_start)-(profile.transfers()-wave_copies); }
    if(clock.shared) {
        double clock_copies=profile.transfers();
        auto start=Clock::now();
        clock.update(g,s,electrical.p,late_sl.p,early_sl.p);
        opposite.update(g,s,electrical.p,late_sl.p,early_sl.p);
        profile.clocks+=seconds(start)-(profile.transfers()-clock_copies);
    }
    bool inspect=tape || !cfg.trace_pins.empty();
    vector<double> compact;
    bool refresh=tape && sparse && phase_data.host_valid;
    if(!reuse && (!sparse || !tape)) {cache.host_values.reset();cache.host_parent.reset();}
    if(refresh) {
        la=move(tape->at[0]);ea=move(tape->at[1]);ls=move(tape->sl[0]);es=move(tape->sl[1]);
        const int stride=cols+3+4*K;
        GPU<double> data(cone.slots.size()*size_t(stride));
        cu(cudaError_t(dsta_gather_state(cone.slots.size(),cols,K,cone.device_slots->p,nodes.p,late.p,early.p,
                 late_sl.p,early_sl.p,ltag.p,etag.p,le.p,ee.p,cache.parent->p,data.p)));
        auto changes=data.get();
        for(size_t i=0;i<cone.slots.size();i++) {
            int v=s.nodes[2*cone.slots[i]];const double* q=changes.data()+i*stride;
            for(int j=0;j<cols;j++) la[size_t(v)*cols+j]=*q++;
            ea[v]=*q++;ls[v]=*q++;es[v]=*q++;
            for(int h=0;h<2;h++) {
                int pred=*q++;
                if(cache.host_parent) (*cache.host_parent)[2*v+h]=pred;
                for(int j=0;j<K;j++) tape->tags[h][size_t(v)*K+j]=*q++;
                for(int j=1;j<K;j++) tape->extra[h][size_t(v)*(K-1)+j-1]=*q++;
            }
        }
    } else if(inspect) {
        la=late.get();ea=early.get();ls=late_sl.get();es=early_sl.get();
    } else if(!device_slack) {
        GPU<double> values(endpoints.ids.size()*(cols+3));
        cu(cudaError_t(dsta_gather_checks(endpoints.ids.size(),cols,endpoints.device_ids->p,late.p,early.p,
                                         late_sl.p,early_sl.p,values.p)));
        compact=values.get();
    }
    auto at=[&](int v,int lane){return inspect?la[size_t(cols)*v+lane]:compact[size_t(endpoints.pos[v])*(cols+3)+lane];};
    auto early_at=[&](int v){return inspect?ea[v]:compact[size_t(endpoints.pos[v])*(cols+3)+cols];};
    auto transition=[&](int v,int h){return inspect?(h?es[v]:ls[v]):compact[size_t(endpoints.pos[v])*(cols+3)+cols+1+h];};
    cache.valid=cfg.graph_slew && parallel;
    if (tape || (!cfg.trace_pins.empty() && electrical.p)) {
        if(!reuse && sparse && cache.host_values && cache.valid) {
            int count=cone.edge_level.back();
            GPU<rcmodel::Result> selected(size_t(2)*count);
            cu(cudaError_t(dsta_gather_samples(count,cone.device_edges->p,electrical.p,selected.p)));
            auto changes=selected.get();size_t i=0;
            for(int k:cone.slots) for(I j=s.row[k];j<s.row[k+1];j++)
                for(int h=0;h<2;h++) (*cache.host_values)[2*j+h]=changes[i++];
            if(!refresh) cache.host_parent.reset();
        } else if(!cache.valid || !cache.host_values) {
        GPU<rcmodel::Result> values(2*s.order.size());
        cu(cudaError_t(dsta_sample_values(s.order.size(),electrical.p,values.p)));
        cache.host_values=make_shared<vector<rcmodel::Result>>(values.get());
        }
        if(tape) tape->samples=cache.host_values;
    }
    if(tape) {
        if(!cache.host_parent || !cache.valid) cache.host_parent=make_shared<vector<int>>(cache.parent->get());
        tape->slew_parent=cache.host_parent;
        if(storage->pred && !(refresh && cone.slots.empty())) tape->pred=storage->pred->get();
        for(int h=0;h<2;h++) tape->device[h]={nodes.p,row.p,edges.p,sizes.p,h?etag.p:ltag.p,
            wire.p,xs.p,ys.p,zs.p,caps.p,shifts.p,h?early.p:late.p,h?ee.p:le.p,h?early_sl.p:late_sl.p,
            electrical.p,cache.parent->p,K,h?1:cols,int(g.nets.size()),bank.nx,bank.ny,h,nullptr,independent?cache.order->dev_slots->p:nullptr,nullptr,nullptr,0,storage->pred?storage->pred->p:nullptr};
        tape->electric_levels=independent?&cache.order->levels:nullptr;
        if(!refresh) {
            tape->tags[0]=ltag.get(); tape->tags[1]=etag.get();
            tape->extra[0]=le.get(); tape->extra[1]=ee.get();
        }
    }
    phase_data.host_valid=tape || (sparse && cone.slots.empty() && phase_data.host_valid);
    if (!cfg.trace_pins.empty()) {
        const vector<rcmodel::Result> empty;
        const auto& values=cache.host_values?*cache.host_values:empty;
        vector<char> watch(g.pins.size());
        for(int pin=0;pin<int(watch.size());pin++) watch[pin]=cfg.trace_pins.count(g.name(pin));
        for(size_t j=0;j<s.order.size() && !values.empty();j++) {
            const auto& a=g.arcs[s.order[j]];
            if(!watch[a.s/2] || !watch[a.d/2]) continue;
            py::dict rec;
            rec["arc"]=s.order[j]; rec["src"]=g.name(a.s/2); rec["dst"]=g.name(a.d/2);
            rec["from_rf"]=a.s%2;rec["rf"]=a.d%2;rec["phase"]=phase;rec["clock"]=dom.port;
            for(int h=0;h<2;h++) {
                const auto& val=values[2*j+h];
                rec[h?"early_delay":"late_delay"]=isfinite(val.slew)?val.delay:NAN;
                rec[h?"early_slew":"late_slew"]=val.slew;
                size_t n=g.nets.size(), lane=(2*h+a.d%2)*n+a.net;
                rec[h?"early_cap":"late_cap"]=g.caps[lane];
                rec[h?"early_far":"late_far"]=g.caps[4*n+lane];
                rec[h?"early_rpi":"late_rpi"]=g.caps[8*n+lane];
            }
            cfg.trace.append(rec);
        }
        for (int pin=0;pin<int(g.pins.size());pin++) {
            string name = g.name(pin);
            if (!cfg.trace_pins.count(name)) continue;
            for(int rf=0;rf<2;rf++) {
                int v=2*pin+rf, net=g.pins[pin].net;
                py::dict rec;
                rec["pin"]=name; rec["rf"]=rf; rec["phase"]=phase; rec["clock"]=dom.port;
                rec["late"]=la[v*cols]; rec["early"]=ea[v];
                if (cols==3) { rec["pi"]=la[v*cols+1]; rec["no_latency"]=la[v*cols+2]; }
                rec["late_slew"]=ls[v]; rec["early_slew"]=es[v];
                rec["late_cap"]=g.caps[rf*g.nets.size()+net];
                rec["early_cap"]=g.caps[(2+rf)*g.nets.size()+net];
                cfg.trace.append(rec);
            }
        }
    }
    auto endpoint_start = boundary();
    double transfer_start=profile.upload+profile.download;
    for (int hold = 0; hold < 2; hold++) {
        auto& selected=phase_data.selected[hold];
        if(!phase_data.data[hold]) {
        vector<I> data,clk;
        for (int j = 0; j < int(g.checks.size()); j++) {
            const auto &c = g.checks[j];
            if (c.hold != hold || (!clock.reachable[c.ck] && !opposite.reachable[c.ck]))
                continue;
            selected.push_back(j);
            data.push_back(c.pin);
            I id=clock.id[c.ck];
            if(!clock.reachable[c.ck] && opposite.id[c.ck]) {
                id=-1-opposite.id[c.ck];phase_data.cross_capture[hold]=true;
            }
            clk.push_back(id);
        }
        phase_data.data[hold]=make_unique<GPU<I>>(data);phase_data.capture[hold]=make_unique<GPU<I>>(clk);
        }
        auto& dp=*phase_data.data[hold];auto& cp=*phase_data.capture[hold];
        GPU<double> chosen(selected.size());
        GPU<int2> winners((tape || !cfg.trace_pins.empty())?selected.size():0);
        if(phase_data.cross_capture[hold]) {
            if(!phase_data.opposite_paths) phase_data.opposite_paths=make_unique<GPU<I>>(opposite.paths);
            if(!phase_data.launch_spread) {
                auto spread=[](const Clocks& c) {
                    vector<double> values(c.paths.size());
                    for(size_t j=0;j<values.size();j++) if(c.paths[j]>=0) {
                        const auto& x=c.time(c.paths[j]);values[j]=abs(x.at[0]-x.at[1]);
                    }
                    return make_unique<GPU<double>>(values);
                };
                phase_data.launch_spread=spread(clock);phase_data.capture_spread=spread(opposite);
            }
            cu(cudaError_t(dsta_choose_phases(selected.size(), K, clock.depth, hold?1:cols, hold?cols:1, !hold, dp.p,
                cp.p,path.p,hold?etag.p:ltag.p,hold?early.p:late.p,hold?late.p:early.p,
                hold?ee.p:le.p,chosen.p,winners.p,opposite.depth,phase_data.opposite_paths->p,
                phase_data.launch_spread->p,phase_data.capture_spread->p)));
        } else cu(cudaError_t(dsta_choose_record(selected.size(), K, clock.depth, hold ? 1 : cols, hold ? cols : 1, !hold, dp.p,
                                   cp.p, path.p, hold ? etag.p : ltag.p, hold ? early.p : late.p,
                                   hold ? late.p : early.p, hold ? ee.p : le.p, chosen.p, winners.p)));
        if(device_slack) {
            if(!phase_data.ops[hold]) {
                vector<EndpointOp> ops;
                auto index=[&](int rf){return 2*endpoints.score_index[rf/2]+rf%2;};
                for(int j:selected) {
                    const auto& c=g.checks[j];
                    bool same=clock.reachable[c.ck];
                    const auto& ck=(same?clock:opposite).time(c.ck);
                    double span=same?(hold?0.:dom.period):((phase==hold)?dom.fall:dom.period-dom.fall);
                    EndpointOp op{c.pin,index(c.pin),c.tab,ck.at[1-hold],span,ck.slew[1-hold],
                                  cfg.gate_margin[hold][c.pin%2],INFINITY,0.};
                    const auto& pin=g.pins[c.pin/2];
                    if(!hold && c.tab>=0 && pin.inst>=0 && g.tech.masters[g.inst[pin.inst].master].latch) {
                        int open=c.ck^1;auto& clk=clock.reachable[open]?clock:opposite;
                        if(clk.reachable[open]) {
                            op.open=clk.time(open).at[1];op.window=(same?phase:1-phase)?dom.fall:dom.period-dom.fall;
                        }
                    }
                    ops.push_back(op);
                }
                if(dom.io) for(const auto& p:g.ports) if(!p.input && p.pin>=0 && !contains(cfg.to,p.name)) {
                    double req=cfg.out_req;
                    for(const auto& o:cfg.output_overrides) {
                        istringstream patterns(o.first);string pat;
                        while(patterns>>pat) if(!fnmatch(pat.c_str(),string(p.name).c_str(),0)) req=o.second;
                    }
                    double span=phase?dom.fall:0.;
                    for(int rf=0;rf<2;rf++) {
                        int v=2*p.pin+rf;
                        ops.push_back({v,index(v),-1,hold?req:req+dom.period-span,span,0.,0.,INFINITY,0.});
                    }
                }
                phase_data.ops[hold]=make_unique<GPU<EndpointOp>>(ops);
            }
            auto& ops=*phase_data.ops[hold];
            CheckBank table{xs.p,ys.p,zs.p,sizes.p,bank.nx,bank.ny,cols,cfg.unc[hold],cfg.budgets[0],
                            cfg.budgets[1],cfg.budgets[2]};
            cu(cudaError_t(dsta_score(ops.n,selected.size(),hold,ops.p,table,chosen.p,hold?early.p:late.p,
                                      hold?early_sl.p:late_sl.p,device_slack+2*hold*endpoints.pins.size())));
            continue;
        }
        auto arr = chosen.get();
        auto win=winners.get();
        for (size_t i = 0; i < selected.size(); i++) {
            auto c = g.checks[selected[i]];
            bool same = clock.reachable[c.ck];
            const auto &ck = (same ? clock : opposite).time(c.ck);
            // Capture the next edge for setup and the preceding edge for hold.
            double span =
                same ? (hold ? 0. : dom.period) : ((phase == hold) ? dom.fall : dom.period - dom.fall);
            double m =
                c.tab < 0 ? cfg.gate_margin[hold][c.pin%2] : g.tech.tables[c.tab].value(transition(c.pin,hold), ck.slew[1 - hold]);
            double v = hold ? arr[i] - ck.at[0] + span - cfg.unc[1] : ck.at[1] + span - arr[i] - cfg.unc[0];
            int expr=CheckClock;
            if (!hold && cfg.budget && cfg.budgets[0]-at(c.pin,1)<v) {
                expr=CheckInput; v=cfg.budgets[0]-at(c.pin,1);
            }
            double endpoint_slack = v - m;
            // A transparent latch checks availability at its opening edge.
            // Borrowing within the transparent interval consumes positive slack;
            // a violation is measured at the closing edge including setup time.
            const auto &data_pin = g.pins[c.pin / 2];
            if (!hold && c.tab >= 0 && data_pin.inst >= 0 &&
                g.tech.masters[g.inst[data_pin.inst].master].latch) {
                const int open = c.ck ^ 1;
                const Clocks &open_clock = clock.reachable[open] ? clock : opposite;
                if (open_clock.reachable[open]) {
                    bool close_on_fall = (same ? phase : 1 - phase) != 0;
                    double window = close_on_fall ? dom.fall : dom.period - dom.fall;
                    double until_open = open_clock.time(open).at[1] + span - window - arr[i] - cfg.unc[0];
                    if (max(0.,until_open)<endpoint_slack) {
                        expr=until_open>0. ? LatchOpen : Constant;
                        endpoint_slack=max(0.,until_open);
                    }
                }
            }
            if (!cfg.trace_pins.empty() && cfg.trace_pins.count(g.name(c.pin/2))) {
                py::dict rec;
                rec["check"]=hold?"hold":"setup"; rec["pin"]=g.name(c.pin/2); rec["rf"]=int(c.pin%2);
                rec["phase"]=phase; rec["clock"]=dom.port; rec["margin"]=m;
                rec["capture"]=ck.at[1-hold]; rec["corrected_arrival"]=arr[i];
                if(isfinite(arr[i])) {
                    int rank=win[i].x,common=win[i].y;
                    I tag;const auto& tags=hold?etag:ltag;
                    cu(cudaMemcpy(&tag,tags.p+size_t(K)*c.pin+rank,sizeof(tag),cudaMemcpyDeviceToHost));
                    double raw=hold?ea[c.pin]:la[size_t(cols)*c.pin];
                    if(rank) cu(cudaMemcpy(&raw,(hold?ee.p:le.p)+size_t(K-1)*c.pin+rank-1,sizeof(raw),cudaMemcpyDeviceToHost));
                    rec["launch_rank"]=rank;rec["launch_tag"]=tag;rec["raw_arrival"]=raw;
                    rec["crpr_ps"]=abs(raw-arr[i]);
                    int common_rf=common < -1 ? -2-common : common;
                    rec["common_rf"]=common_rf;
                    if(common_rf>=0) {
                        rec["common_pin"]=g.name(common_rf/2);
                        rec["common_phase"]=common < -1 ? 1-phase : phase;
                    }
                    int last=-1;
                    for(int j=0;j<clock.depth && clock.paths[tag*clock.depth+j]>=0;j++) last=clock.paths[tag*clock.depth+j];
                    if(last>=0) rec["launch_pin"]=g.name(last/2);
                }
                rec["slack"]=endpoint_slack; cfg.trace.append(rec);
            }
            if (isfinite(endpoint_slack) && endpoint_slack<slack[hold][c.pin]) {
                slack[hold][c.pin]=endpoint_slack;
                if(tape) choices[hold][c.pin]={ti,selected[i],expr,tape?win[i].x:0,tape?win[i].y:-1};
            }
        }
        if (dom.io)
            for (auto &p : g.ports) {
                if (p.input || p.pin < 0 || contains(cfg.to, p.name))
                    continue;
                double output_req=cfg.out_req;
                for(const auto& o:cfg.output_overrides) {
                    istringstream patterns(o.first);string pat;
                    while(patterns>>pat) if(!fnmatch(pat.c_str(),string(p.name).c_str(),0)) output_req=o.second;
                }
                for (int rf = 0; rf < 2; rf++) {
                    int v = 2 * p.pin + rf;
                    double res =
                        hold ? early_at(v) - output_req + (phase ? dom.fall : 0.) - cfg.unc[1]
                             : output_req + dom.period - (phase ? dom.fall : 0.) - at(v,0) - cfg.unc[0];
                    if (cfg.budget)
                        res = hold
                                  ? INFINITY
                                  : min(cfg.budgets[1] - at(v,2), cfg.budgets[2] - at(v,1));
                    if (isfinite(res) && res<slack[hold][v]) {
                        slack[hold][v]=res;
                        if(tape) {
                            int expr=!cfg.budget ? PortData : (cfg.budgets[1]-at(v,2)<=cfg.budgets[2]-at(v,1) ? PortReg : PortInput);
                            choices[hold][v]={ti,-1,expr};
                        }
                    }
                }
            }
    }
    if(tape) {
        tape->at[0]=move(la); tape->at[1]=move(ea); tape->sl[0]=move(ls); tape->sl[1]=move(es);
    }
    if (profile.enabled) { cu(cudaDeviceSynchronize()); profile.endpoint += seconds(endpoint_start)-(profile.upload+profile.download-transfer_start); }
}

// Geometry, topology, Liberty tables and the static device buffers survive
// between iterations. Each evaluate call specifies absolute deltas from the
// prepared nominal design. Unmodified clock cones reuse their timing samples.
struct Prepared {
    int workers, device;
    Tech tech;
    Config cfg;
    Graph g;
    Schedule s;
    Bank b;
    GPU<double> xs,ys,zs,cap,ext;
    GPU<I> sizes,nodes,row;
    vector<unique_ptr<Clocks>> clocks;
    vector<bool> has_falling;
    ElectricalCache electrical;
    Jacobians jacobians;
    vector<unique_ptr<PackedPhase>> packed;
    GPU<int> dst;
    EndpointIndex endpoints;
    unique_ptr<GPU<double>> shifts;
    DirtyCone cone;
    bool session=false,diagnostics=false;
    vector<int> roots;
    unordered_map<View,int> net_index;
    map<int,array<double,4>> old_caps;
    vector<int> old_edges;
    Prepared(const string& def,py::list packs,py::dict config,py::dict rc,int workers,int device):
        workers(workers),device(device),tech(packs),cfg(config),g(def,tech,cfg,rc),s(g),b(tech),
        xs(b.x),ys(b.y),zs(b.z),cap(g.caps),ext(g.nets.size()),sizes(b.sizes),nodes(s.nodes),row(s.row),dst(s.dst),endpoints(g),shifts(make_unique<GPU<double>>(g.shift)) {
        packed.resize(2*cfg.domains.size());
        if(any_of(g.arcs.begin(),g.arcs.end(),[](const Arc& a){return a.electrical_only;}) && cfg.graph_slew)
            electrical.order=make_unique<ElectricOrder>(g,s);
        ext.zero();
    }
    void patch(const map<string,double>& loads,const map<int,double>& delays) {
        // Validate the whole change set before committing it.
        if(!loads.empty() && net_index.empty())
            for(int i=0;i<int(g.nets.size());i++) net_index.emplace(g.nets[i].name,i);
        map<int,array<double,4>> next;
        int n=g.nets.size();
        for(const auto& [name,delta]:loads) {
            auto it=net_index.find(name);
            require(it!=net_index.end() && isfinite(delta),"Invalid driver net or load "+name);
            int i=it->second;
            for(int h=0;h<4;h++) {
                double base=old_caps.count(i)?old_caps.at(i)[h]:g.caps[h*n+i];
                require(base+delta>=g.caps[(4+h)*n+i],"Negative near-end capacitance on "+name);
                next[i][h]=base+delta;
            }
        }
        for(auto [e,d]:delays) require(e>=0 && size_t(e)<g.arcs.size() && isfinite(d),"Invalid native arc shift");
        roots.clear();
        cone.sparse=false;
        bool dirty=false;
        auto touches_clock=[&](int pin) {
            for(const auto& clk:clocks) if(clk->reachable[pin]) return true;
            return false;
        };
        for(auto [i,orig]:old_caps) {
            if(!next.count(i)) next[i]=orig;
        }
        auto upload=[](const vector<DeviceUpdate>& changes,double* dest) {
            if(changes.size()<=4) {
                for(auto& x:changes) cu(cudaMemcpy(dest+x.index,&x.value,sizeof(double),cudaMemcpyHostToDevice));
            } else {
                GPU<DeviceUpdate> list(changes);
                cu(cudaError_t(dsta_update_values(changes.size(),list.p,dest)));
            }
        };
        vector<DeviceUpdate> loads_changed,edges_changed;
        map<int,array<double,4>> original;
        for(auto [i,values]:next) {
            bool changed=false;
            array<double,4> before;
            for(int h=0;h<4;h++) {
                double& v=g.caps[h*n+i];
                before[h]=old_caps.count(i)?old_caps.at(i)[h]:v;
                if(v!=values[h]) {
                    changed=true; v=values[h];
                    loads_changed.push_back({h*n+i,v});
                }
            }
            if(values!=before) original[i]=before;
            if(!changed || g.nets[i].pins.empty()) continue;
            int pin=2*g.nets[i].pins.front();
            roots.push_back(pin/2);
            electrical.invalidate();
            dirty|=changed && (touches_clock(pin) || touches_clock(pin+1));
        }
        upload(loads_changed,cap.p);
        old_caps.swap(original);
        if(g.shift.empty() && !delays.empty()) {
            g.shift.resize(g.arcs.size());shifts=make_unique<GPU<double>>(g.shift);
        }
        map<int,double> changes=delays;
        for(int e:old_edges) changes.try_emplace(e,0.);
        old_edges.clear();
        for(auto [e,d]:changes) {
            if(d!=0.) old_edges.push_back(e);
            if(g.shift[e]==d) continue;
            int pin=g.arcs[e].d;
            dirty|=touches_clock(pin);
            roots.push_back(pin/2);g.shift[e]=d;
            edges_changed.push_back({e,d});
        }
        upload(edges_changed,shifts->p);
        auto invalidate_checks=[&](){for(auto& pack:packed) if(pack) {
            pack->launch_spread.reset();pack->capture_spread.reset();
            for(auto& ops:pack->ops) ops.reset();
        }};
        if(dirty){clocks.clear();has_falling.clear();invalidate_checks();}
        else if(!clocks.empty() && cfg.graph_slew && cfg.electrical=="edge")
            cone.build(g,s,roots,!electrical.valid);
        if(!loads_changed.empty() && cfg.share_clock) for(auto& c:clocks) {
            if(!cone.sparse || any_of(cone.slots.begin(),cone.slots.end(),[&](int k){return c->reachable[s.nodes[2*k]];}))
                {c->ready=false;invalidate_checks();}
        }

    }
    py::dict evaluate(int K,const string& out,double build_seconds) {
    if(K==0) {
        K=int(s.launch_rf.size())+1;
    }
    if(cfg.record) require((K==1 || K==2 || K==4 || K==8) && s.order.size()<=size_t(INT_MAX)/(K+2),
                            "Forward predecessor recording requires K=1/2/4/8 and 32-bit packed arc indices");
    if(K>8 && electrical.partial) {
        electrical.partial.reset();electrical.partial_slots.reset();electrical.partial_used.reset();
    }
    if(K>32) {
        size_t free=0,total=0;cu(cudaMemGetInfo(&free,&total));
        size_t labels=size_t(K)*2*g.pins.size();
        // Both lanes carry a tag and an arrival per retained label.
        if(labels>free/(2*(sizeof(I)+sizeof(double)))) throw runtime_error("Launch candidates out of memory");
    }
    auto t = Clock::now();
    vector<double> slack[2];
    bool backward=!cfg.objective.empty();
    vector<Choice> choices[2];
    vector<PhaseTape> tapes;
    vector<PackedPhase*> owners;
    if(backward || diagnostics) for(auto& v: choices) v.resize(2*g.pins.size());
    bool score_gpu=!backward && !diagnostics && cfg.trace_pins.empty() && !endpoints.pins.empty();
    GPU<double> device_slack(score_gpu?vector<double>(4*endpoints.pins.size(),INFINITY):vector<double>{});
    if(!score_gpu || !out.empty()) for (auto &v : slack)
        v.assign(2 * g.pins.size(), INFINITY);
    if(clocks.empty()) {
        double clock_copies=profile.transfers();
        auto clock_start=Clock::now();
        for(const auto& dom:cfg.domains) {
            int root=2*g.ports.at(g.port_map.at(dom.port)).pin;
            clocks.emplace_back(make_unique<Clocks>(g,s,root));
            clocks.emplace_back(make_unique<Clocks>(g,s,root+1));
            const auto& fall=*clocks.back();
            bool launches=any_of(s.launch_rf.begin(),s.launch_rf.end(),[&](int v){return fall.reachable[v];});
            bool outputs=any_of(g.ports.begin(),g.ports.end(),[&](const Port& p){
                return !p.input && p.pin>=0 && (fall.reachable[2*p.pin] || fall.reachable[2*p.pin+1]);
            });
            has_falling.push_back(launches || outputs);
        }
        profile.clocks+=seconds(clock_start)-(profile.transfers()-clock_copies);
    }
    for(size_t domain=0;domain<cfg.domains.size();domain++) {
        const auto& dom=cfg.domains[domain];
        auto& rising=clocks[2*domain]; auto& falling=clocks[2*domain+1];
        auto phase=[&](int p,Clocks& clk,Clocks& opp) {
            auto& pack=packed[2*domain+p];
            if(!pack) pack=make_unique<PackedPhase>(g,s,clk);
            PhaseTape* tape=nullptr;
            if(backward || diagnostics) {
                owners.push_back(pack.get());tapes.push_back(move(pack->host));
                tape=&tapes.back(); tape->clock=&clk; tape->opposite=&opp;
            }
            analyze(g,s,dom,p,clk,opp,K,b,xs,ys,zs,sizes,cap,ext,nodes,row,slack,tape,choices,int(tapes.size())-1,*pack,electrical,dst,endpoints,cone,session,*shifts,device_slack.p);
        };
        phase(0,*rising,*falling);
        if(has_falling[domain]) phase(1,*falling,*rising);
    }
    double prop = seconds(t);
    py::dict result, timing;
    double export_copies=profile.transfers();
    auto export_start=Clock::now();
    ofstream f;
    if (!out.empty()) {
        f.open(out);
        require(bool(f), "Cannot write " + out);
        f << "check\tendpoint\trf\tslack_ps\n" << setprecision(17);
    }
    vector<double> metrics;
    if(score_gpu) {
        if(out.empty()) {
            GPU<double> stats(7);cu(cudaError_t(dsta_objectives(endpoints.pins.size(),device_slack.p,stats.p)));
            metrics=stats.get();
        } else {
            auto compact=device_slack.get();
            for(int h=0;h<2;h++) for(size_t k=0;k<endpoints.pins.size();k++) for(int rf=0;rf<2;rf++)
                slack[h][2*endpoints.pins[k]+rf]=compact[2*(h*endpoints.pins.size()+k)+rf];
        }
    }
    int count=metrics.empty()?0:int(metrics[6]);
    if(metrics.empty()) for (int i:endpoints.pins) {
        if (isfinite(slack[0][2 * i]) || isfinite(slack[0][2 * i + 1]) || isfinite(slack[1][2 * i]) ||
            isfinite(slack[1][2 * i + 1]))
            count++;
    }
    for (int h = 0; h < 2; h++) {
        double wns = 0., tns = 0.;
        int rf_count = 0;
        const char *kind = h ? "hold" : "setup";
        if(metrics.empty()) for (int i:endpoints.pins) {
            double worst = min({0., slack[h][2 * i], slack[h][2 * i + 1]});
            wns = min(worst, wns);
            tns += worst;
            for (int rf = 0; rf < 2; rf++)
                if (isfinite(slack[h][2 * i + rf])) {
                    rf_count++;
                    if (f.is_open())
                        f << kind << '\t' << g.name(i) << '\t' << rf << '\t' << slack[h][2 * i + rf] << '\n';
                }
        }
        if(!metrics.empty()){wns=metrics[3*h];tns=metrics[3*h+1];rf_count=metrics[3*h+2];}
        py::dict m;
        m["wns_ps"] = wns;
        m["tns_ps"] = tns;
        m["endpoint_edges"] = rf_count;
        timing[kind] = m;
    }
    if (profile.enabled) {
        py::dict phases;
        if(f.is_open()) f.flush();
        phases["summary_and_output_s"]=seconds(export_start)-(profile.transfers()-export_copies);
        phases["def_s"] = profile.def;
        phases["rc_s"] = profile.rc;
        phases["h2d_s"] = profile.upload;
        phases["d2h_s"] = profile.download;
        phases["forward_s"] = profile.forward;
        phases["endpoint_s"] = profile.endpoint;
        phases["clocks_s"] = profile.clocks;
        result["profile"] = phases;
    }
    if (!cfg.trace_pins.empty()) result["trace"]=cfg.trace;
    result["launch_candidates"]=K;
    if(session) {
        result["sparse_update"]=cone.sparse;
        result["scheduled_rf_pins"]=cone.sparse?cone.slots.size():s.nodes.size()/2;
    }
    if(diagnostics) {
        // Diagnostic-only, bitwise fingerprints of all RF states including unreachable slots.
        auto hash=[](const auto& v){
            uint64_t h=14695981039346656037ULL;
            const unsigned char* bytes=reinterpret_cast<const unsigned char*>(v.data());
            for(size_t i=0;i<v.size()*sizeof(v[0]);i++) h=(h^bytes[i])*1099511628211ULL;
            return h;
        };
        py::list states;
        for(auto& t:tapes) for(int h=0;h<2;h++) states.append(py::make_tuple(hash(t.at[h]),hash(t.sl[h]),hash(t.tags[h]),hash(t.extra[h]),hash(*t.slew_parent),hash(t.pred)));
        result["phase_states"]=states;
        result["endpoint_states"]=py::make_tuple(hash(slack[0]),hash(slack[1]),hash(choices[0]),hash(choices[1]));
    }
    result["timing"] = timing;
    result["pins"] = g.pins.size();
    result["nets"] = g.nets.size();
    result["rf_arcs"] = g.arcs.size();
    result["endpoint_pins"] = count;
    if(backward) {
        auto reverse_start=Clock::now();
        if(session && cfg.graph_slew && cfg.reverse!="cpu" && cfg.objective=="tns" && s.order.size()>2000000) {
            if(!electrical.partial) {
                size_t available=0,total=0;cu(cudaMemGetInfo(&available,&total));
                size_t slots=2*s.order.size(), n=2*g.pins.size();
                size_t reserve=n*(K+3)*sizeof(double)+(s.order.size()+g.nets.size())*sizeof(double)+(256ULL<<20);
                if(available>reserve+slots*sizeof(int)) {
                    size_t count=min(slots,(available-reserve-slots*sizeof(int))/sizeof(LocalPartial));
                    count=min(count,max(size_t(65536),s.order.size()/3));
                    if(count) {
                        electrical.partial=make_unique<GPU<LocalPartial>>(count);
                        electrical.partial_slots=make_unique<GPU<int>>(slots);
                        electrical.partial_used=make_unique<GPU<int>>(1);
                        electrical.partial_used->zero();electrical.partial_slots->zero();
                        cu(cudaMemset(electrical.partial->p,0xff,count*sizeof(LocalPartial)));
                    }
                }
            }
            if(electrical.partial) for(auto& t:tapes) for(auto& v:t.device) {
                v.partial=electrical.partial->p;v.partial_slots=electrical.partial_slots->p;
                v.partial_used=electrical.partial_used->p;v.partial_capacity=electrical.partial->n;
            }
        }
        result["gradients"]=reverse_native(g,s,K,tapes,choices,slack,jacobians,endpoints.pins);
        double reverse_elapsed=seconds(reverse_start);
        result["backward_seconds"]=reverse_elapsed;
        prop+=reverse_elapsed;
    }
    if(session) for(size_t i=0;i<owners.size();i++) owners[i]->host=move(tapes[i]);
    result["build_seconds"] = build_seconds;
    result["propagate_and_gradient_seconds"] = prop;
    return result;
}

};
unique_ptr<Prepared> prepare(const string& def,py::list tech,py::dict config,py::dict rc,int workers,int device) {
    if(workers<1) throw invalid_argument("workers must be positive");
    omp_set_num_threads(workers);
    cu(cudaSetDevice(device));
    return make_unique<Prepared>(def,tech,config,rc,workers,device);
}
py::dict run(const string& def,py::list tech,py::dict config,py::dict rc,int workers,int K,int device,const string& out) {
    profile={};
    profile.enabled=config.contains("profile") && config["profile"].cast<bool>();
    auto start=Clock::now();
    auto prepared=prepare(def,tech,config,rc,workers,device);
    return prepared->evaluate(K,out,seconds(start));
}

#include "native_liberty.hpp"

PYBIND11_MODULE(_native_design, m) {
    m.def("liberty", &liberty::parse);
    m.def("devices", []() {
        int n = 0;
        return cudaGetDeviceCount(&n) == cudaSuccess ? n : 0;
    });
    py::class_<Prepared>(m,"Prepared").def("evaluate",[](Prepared& p,int k,const map<string,double>& loads,
                        const map<int,double>& shifts,const string& objective,bool diagnostics,bool full,const string& reverse) {
        require(k>=0 && (objective.empty() || objective=="wns" || objective=="tns"),"Invalid objective or candidates");
        cu(cudaSetDevice(p.device)); omp_set_num_threads(p.workers);
        require(reverse=="auto" || reverse=="cpu" || reverse=="gpu","Invalid reverse backend");
        profile={}; p.cfg.reverse=reverse; p.cfg.objective=objective; p.session=true; p.diagnostics=diagnostics;
        p.patch(loads,shifts);
        if(full) {p.cone.sparse=false; p.electrical.invalidate();}
        return p.evaluate(k,"",0.);
    });
    m.def("prepare",&prepare);
    m.def("run", &run);
}
