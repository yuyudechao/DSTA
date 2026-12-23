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
#include <unordered_set>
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
                               rcmodel::Drive *, rcmodel::Drive *, void *, int, int, const int *, const int *, const I *, bool, int*, int*, unsigned char*, cudaStream_t);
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
    void get_into(vector<T>& v) {
        v.resize(n);
        if (n) {
            auto stamp = boundary();
            cu(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
            if (profile.enabled) { cu(cudaDeviceSynchronize()); profile.download += seconds(stamp); }
        }
    }
    vector<T> get() {
        vector<T> v;
        get_into(v);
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
struct CellState {
    int master;
    Location p;
    bool operator==(const CellState& b) const {
        return master==b.master && p.x==b.p.x && p.y==b.p.y &&
               p.flip_x==b.p.flip_x && p.flip_y==b.p.flip_y;
    }
};
using CellEdits = map<int,CellState>;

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
    bool graph_slew=true, dense=false, share_clock=true, record=false, indexed=false;
    bool cuda_graph=true, allow_wide_cones=false;
    int buffer_capacity=0;
    string reverse="auto";
    double data_slew=0.;
    set<string> trace_pins;
    mutable py::list trace;
    string objective;
    map<string,double> added_load;
    map<int,double> shifts;
    double pi, out_req, unc[2], slew, load, budgets[3];
    explicit Config(py::dict d) {
        if(d.contains("allow_wide_cones")) allow_wide_cones=d["allow_wide_cones"].cast<bool>();
        if(d.contains("cuda_graph")) cuda_graph=d["cuda_graph"].cast<bool>();
        if(d.contains("buffer_capacity")) buffer_capacity=d["buffer_capacity"].cast<int>();
        require(buffer_capacity>=0 && buffer_capacity<=INT_MAX/4,"Invalid buffer capacity");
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
    vector<int8_t> net_logic;
    int base_pins=0,base_nets=0,base_arcs=0,base_inst=0;
    // A buffer ECO changes the fanout of wire drivers, never cell fanins.
    unordered_map<int,int> routed; // driver pin -> new net, or -1 if disconnected
    struct Stage { int driver=-1, depth=0; };
    vector<Stage> inserted;
    bool interleaved=false;
    int removed=0,added=0;
    void reserve_buffers();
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
        inst.reserve(cells+cfg.buffer_capacity);inst_map.reserve(cells);
        nets.reserve(net_count+cfg.buffer_capacity);pins.reserve(3*net_count+2*cfg.buffer_capacity);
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
                    locate(p,pt,cell.p);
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
        reserve_buffers();
        schedule();
        if (cfg.buffer_capacity) {
            int last=*max_element(level.begin(),level.begin()+base_pins);
            for(int p=base_pins;p<int(pins.size());p++) level[p]=last+1+(p-base_pins)%2;
        }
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
    static void locate(Pin& pin, const PinType& type, const Location& p) {
        pin.x = p.x + (p.flip_x ? type.w - type.x : type.x);
        pin.y = p.y + (p.flip_y ? type.h - type.y : type.y);
    }
    // STAs for a trial and a fresh DEF must build the identical placement tree.
    array<double,20> net_rc(int ni, Arc* wires, const CellEdits* edits=nullptr) const;
    void make_arcs();
    void schedule();
    void clock_gates();
};

array<double,20> Graph::net_rc(int ni, Arc* wires, const CellEdits* edits) const {
    const auto &net = nets[ni];
    const auto &terminals = net.pins;
    const int n = terminals.size();
    bool trunk = net.clock;
    array<double,20> params{};
    auto state = [&](int i) -> CellState {
        if (edits) {
            auto it=edits->find(i);
            if (it!=edits->end()) return it->second;
        }
        return {inst[i].master,inst[i].p};
    };
    auto point = [&](int id) {
        Pin pin = pins[id];
        if (edits && pin.inst>=0) {
            auto cell=state(pin.inst);
            locate(pin,tech.masters[cell.master].pins[pin.type],cell.p);
        }
        if (pin.inst >= 0 && tech.masters[inst[pin.inst].master].pins[pin.type].clock_input)
            trunk = false;
        return placement::Point{int(floor(pin.x * units + 1e-8)), int(floor(pin.y * units + 1e-8))};
    };
    const auto &thresholds = this->thresholds(terminals[0]);
    for (int rf = 0; rf < 2; rf++)
        for (int k = 0; k < 4; k++)
            params[12 + rf * 4 + k] = thresholds[5 * rf + k];
    // Two-terminal nets and three-terminal forks need at most four nodes.
    // Avoid building heap-allocated adjacency lists for both common cases.
    using Lanes=array<double,4>;
    struct Node {
        int parent=-1;
        double len=0.;
        Lanes charge{}, pin_load{}, second{}, third{}, delay{};
    };
    Node small[4];
    int visit[4]={0,1,2,3};
    Node* node=small;
    int* order=visit;
    int sz=n;
    vector<Node> large;
    vector<int> queue;
    if(n<=3) {
        auto a=point(terminals[0]);
        if (n==2) {
            node[1].parent=0;
            node[1].len=placement::distance(a,point(terminals[1]))/units;
        } else if(n==3) {
            auto b=point(terminals[1]), d=point(terminals[2]);
            auto fork=placement::fork_point(a,b,d);
            node[3].parent=0;
            node[1].parent=node[2].parent=3;
            node[3].len=placement::distance(a,fork)/units;
            node[1].len=placement::distance(b,fork)/units;
            node[2].len=placement::distance(d,fork)/units;
            visit[1]=3; visit[2]=1; visit[3]=2;
            sz=4;
        }
    } else {
        vector<placement::Point> xy;
        xy.reserve(n);
        for (int pin:terminals) xy.push_back(point(pin));
        placement::Tree tree(move(xy));
        sz=tree.points.size();
        large.resize(sz);
        node=large.data();
        queue.reserve(sz);
        queue.push_back(0);
        for (size_t pos=0;pos<queue.size();++pos) {
            int a=queue[pos];
            for (int b:tree.adjacent[a]) if(b!=node[a].parent) {
                node[b].parent=a;
                node[b].len=placement::distance(tree.points[a],tree.points[b])/units;
                queue.push_back(b);
            }
        }
        order=queue.data();
        sz=queue.size();
    }
    const auto [r,c]=rc[trunk];
    for (int j = 0; j < n; j++) {
        const auto &pin = pins[terminals[j]];
        if (pin.inst < 0) {
            if (j)
                node[j].charge.fill(cfg.load);
        } else {
            const auto &pt = tech.masters[edits?state(pin.inst).master:inst[pin.inst].master].pins[pin.type];
            for (int l = 0; l < 4; l++)
                node[j].charge[l] = pt.cap + pt.delta[l];
        }
        node[j].pin_load=node[j].charge;
    }
    node[0].charge.fill(0.);
    for (int j = 1; j < n; j++)
        for (int l = 0; l < 4; l++) {
            double q = node[j].pin_load[l], rc = access * q;
            node[j].second[l] = -rc * q;
            node[j].third[l] = rc * rc * q;
        }
    for (int k=1;k<sz;++k) {
        int v=order[k];
        double half = .5 * c * node[v].len;
        for (int l = 0; l < 4; l++) {
            node[v].charge[l] += half;
            node[node[v].parent].charge[l] += half;
        }
    }
    for (int k = sz - 1; k > 0; k--) {
        int v = order[k], p = node[v].parent;
        double resistance = r * node[v].len;
        for (int l = 0; l < 4; l++) {
            double q = node[v].charge[l], rq = resistance * q;
            node[p].charge[l] += q;
            node[p].second[l] += node[v].second[l] - rq * q;
            node[p].third[l] += node[v].third[l] - 2 * rq * node[v].second[l] + rq * rq * q;
        }
    }
    for (int l = 0; l < 4; l++) {
        double q = node[0].charge[l], rq = access * q;
        double m2 = node[0].second[l] - rq * q, m3 = node[0].third[l] - 2 * rq * node[0].second[l] + rq * rq * q;
        node[0].delay[l] = rq;
        q += node[0].pin_load[l];
        params[l] = q;
        if (m2 < 0 && m3 > 0) {
            params[4 + l] = min(q, m2 * m2 / m3);
            params[8 + l] = -m3 * m3 / (m2 * m2 * m2);
        }
    }
    for (int k=1;k<sz;++k) {
        int v=order[k];
        for (int l=0;l<4;++l)
            node[v].delay[l] = node[node[v].parent].delay[l] + r * node[v].len * node[v].charge[l];
    }
    for (int j = 1; j < n; j++)
        for (int rf = 0; rf < 2; rf++)
            wires[2 * (j - 1) + rf] = {2 * terminals[0] + rf,
                                      2 * terminals[j] + rf,
                                      -1,
                                      -1,
                                      ni,
                                      false,
                                      node[j].delay[rf] + access * node[j].pin_load[rf],
                                      node[j].delay[2 + rf] + access * node[j].pin_load[2 + rf]};
    return params;
}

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
    caps.reserve(20ULL*(count+size_t(cfg.buffer_capacity)));
    caps.resize(20ULL * count);
#pragma omp parallel for schedule(dynamic, 128)
    for (int ni = 0; ni < count; ni++) {
        auto params=net_rc(ni,arcs.empty()?nullptr:arcs.data()+start[ni]);
        for(int j=0;j<20;++j) caps[size_t(j)*count+ni]=params[j];
    }
    profile.rc += seconds(rc_start);
    net_logic.assign(nets.size(),-1);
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
    arcs.reserve(offset+cell_start.back()+4ULL*cfg.buffer_capacity);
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
            if (s < 0 || d < 0 ||
                cfg.case_pins.count(m.pins[a.a].name)) {
                arcs[ai++].s = -1;
                continue;
            }
            arcs[ai++] = {2 * s + a.fr, 2 * d + a.to, a.t, a.st, pins[d].net, bool(a.launch), 0.,0.,false,m.latch && !a.launch};
            // A false Liberty when disables timing paths. The transition can
            // still win the graph slew reduction used by the next stage.
            arcs[ai-1].constant_mask=a.enable>=0 && !enabled[a.enable];
            if(touched[i] && !a.launch) {
                auto it=blocked.find({a.a,a.b});
                arcs[ai-1].constant_mask|=logic_at(i,a.a)>=0 || (it!=blocked.end() && it->second);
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

// Reserve one wire fanin per RF input and one positive-unate arc per RF
// output. Inactive rows are masked, have no loads, and follow all DEF rows.
// No original arc id, packed row, or candidate index moves on an ECO.
void Graph::reserve_buffers() {
    base_pins=pins.size(); base_nets=nets.size(); base_arcs=arcs.size(); base_inst=inst.size();
    int count=cfg.buffer_capacity;
    if (!count) return;
    require(base_pins>0 && !tech.masters.empty(),"Empty timing graph");
    require(count<=(INT_MAX-base_arcs)/4 && count<=(INT_MAX/2-base_pins)/2,
            "Buffer reservation exceeds graph index range");
    int root=0;
    for(auto& port:ports) if(port.input && port.pin>=0) {root=port.pin;break;}
    int n=base_nets+count;
    caps.resize(size_t(n)*20);
    for(int h=19;h>=0;--h) {
        if(h) copy_backward(caps.begin()+size_t(h)*base_nets,caps.begin()+size_t(h+1)*base_nets,
                            caps.begin()+size_t(h)*n+base_nets);
        fill_n(caps.begin()+size_t(h)*n+base_nets,count,h>=12?tech.masters[0].thresholds[(h-12)/4*5+h%4]:0.);
    }
    inserted.resize(2*count);
    for(int i=0;i<count;i++) {
        int a=pins.size(), ni=nets.size(), cell=inst.size();
        inst.push_back({{},0,{}, {a,a+1}});
        pins.push_back({cell,0,ni,0.,0.});
        pins.push_back({cell,0,ni,0.,0.});
        nets.push_back({{},{a+1},false});
        for(int j=0;j<4;j++) {
            int rf=j%2;
            arcs.push_back({2*(j<2?root:a)+rf,2*(a+j/2)+rf,-1,-1,ni,false,0.,0.,false,false,true});
        }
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
    const Graph& graph;
    // Insert stages strictly between the original driver's level and all
    // original receivers. Bypassing a buffer only shortens dependencies.
    I rank(int pin,const vector<int>& ranks) const {
        if (pin>=graph.base_pins) {
            auto x=graph.inserted[pin-graph.base_pins];
            if(x.depth) return (I(ranks[x.driver])<<32)+x.depth;
        }
        return I(ranks[pin])<<32;
    }
    I priority(int k) const {
        if (graph.interleaved) {
            int pin=nodes[2*k]/2;
            if (pin>=graph.base_pins) {
                auto x=graph.inserted[pin-graph.base_pins];
                if (x.depth) return (I(levels[graph.level[x.driver]+1])<<32)+x.depth;
            }
        }
        return I(k+1)<<32;
    }
    template<class Visit> void fanout(int v,bool electrical,Visit visit) const {
        const auto& g=graph;
        int pin=v/2;
        if (!g.routed.empty()) {
            auto it=g.routed.find(pin);
            if(it!=g.routed.end()) {
                if(it->second>=0) {
                    const auto& sinks=g.nets[it->second].pins;
                    for(size_t j=1;j<sinks.size();j++) visit(2*sinks[j]+v%2,false);
                }
                return;
            }
        }
        for(int j=g.fanout_offsets[pin];j<g.fanout_offsets[pin+1];j++) {
            const auto& a=g.arcs[g.fanout_arcs[j]];
            if(pin<g.base_pins && a.d/2>=g.base_pins) continue;
            if (a.s==v && (electrical || !(a.electrical_only || a.constant_mask))) visit(a.d,a.launch);
        }
    }
    vector<I> nodes, row;
    vector<int> levels, order, slot, dst,launch_rf,clock_leaf;
    // A wire has no slew table. Use its field for the [begin,end) range
    // of source waveforms. Never read deferred latch arcs before their pass.
    I wave_range(const Arc& a) const {
        if(a.t>=0) return a.st;
        int k=slot[a.s];
        if(k<0 || row[k+1]-row[k]<2 || !graph.cfg.graph_slew || graph.cfg.electrical!="edge") return -1;
        for(I j=row[k];j<row[k+1];j++) {
            const auto& gate=graph.arcs[order[j]];
            if(gate.t<0 || gate.latch_data) return -1;
        }
        return (row[k]<<32)|row[k+1];
    }
    explicit Schedule(const Graph &g):graph(g) {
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
        if (g.interleaved) {
            slots=source;
            auto rank=[&](int k){return s.rank(s.nodes[2*k]/2,ranks);};
            stable_sort(slots.begin(),slots.end(),[&](int a,int b){return rank(a)<rank(b);});
            for(int i=0;i<int(slots.size());i++)
                if(!i || rank(slots[i])!=rank(slots[i-1])) levels.push_back(i);
            levels.push_back(slots.size());
        } else {
        int max_level=0;for(int k:source) max_level=max(max_level,ranks[s.nodes[2*k]/2]);
        levels.assign(max_level+2,0);slots.resize(source.size());
        for(int k:source) levels[1+ranks[s.nodes[2*k]/2]]++;
        partial_sum(levels.begin(),levels.end(),levels.begin());
        auto cursor=levels;
        for(int k:source) slots[cursor[ranks[s.nodes[2*k]/2]]++]=k;
        }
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
    mutable unique_ptr<GPU<int>> reverse_parent;
    const int* parents(const Schedule& s) const {
        if(!reverse_parent) {
            vector<ClockLink> links;
            links.reserve(cone.size());
            for(size_t i=0;i<cone.size();++i) {
                int v=cone[i];
                ClockLink link{v,{-1,-1}};
                for(int j=offsets[i];j<offsets[i+1];++j)
                    for(int h=0;h<2;++h)
                        if(s.order[edge_ids[j]]==time(v).arrival_parent[h]) link.parent[h]=edge_ids[j];
                links.push_back(link);
            }
            GPU<ClockLink> upload(links);
            auto table=make_unique<GPU<int>>(2*id.size());
            cu(cudaMemset(table->p,0xff,table->n*sizeof(int)));
            cu(cudaError_t(dsta_clock_links(upload.n,upload.p,table->p)));
            reverse_parent=move(table);
        }
        return reverse_parent->p;
    }
    bool shared=false,ready=false;
    int depth = 1;
    const Sample &time(int v) const { return samples.at(index[v]); }
    Clocks(const Graph &g, const Schedule &sched, int root)
        : id(2 * g.pins.size()), index(id.size(), -1), reachable(id.size()) {
        vector<int> parent(id.size(), -1);cone.push_back(root);
        shared=g.cfg.share_clock && g.cfg.graph_slew && g.cfg.electrical=="edge";
        reachable[root]=true;
        for(size_t i=0;i<cone.size();i++) {
            sched.fanout(cone[i],false,[&](int d,bool launch){
                if(launch || reachable[d]) return;
                reachable[d]=true;
                cone.push_back(d);
            });
        }
        for(int v:cone) reachable[v]=false;
        cone.erase(cone.begin());
        sort(cone.begin(),cone.end(),[&](int a,int b){
            return sched.priority(sched.slot[a])<sched.priority(sched.slot[b]);
        });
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
        reverse_parent.reset();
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
#include "native_resident.hpp"
#include "native_gpu_groups.hpp"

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
        le(ea.size()*(k-1)),ee(ea.size()*(k-1)),
        lt(ea.size()*k),et(ea.size()*k) {
        lt.zero();et.zero();
        cu(cudaError_t(dsta_init_extra(le.n,le.p,ee.p)));
        if(record) {
            pred=make_unique<GPU<int>>(2*ea.size()*(k+2));
            cu(cudaMemset(pred->p,0xff,pred->n*sizeof(int)));
        }
    }
};
struct EndpointIndex {
    vector<int> pos,ids,pins,score_index;
    unique_ptr<GPU<int>> device_ids;
    int index(int rf) const { return 2*score_index[rf/2]+rf%2; }
    explicit EndpointIndex(const Graph& g):pos(2*g.pins.size(),-1),score_index(g.pins.size(),-1) {
        auto include=[&](int v){if(pos[v]<0){pos[v]=ids.size();ids.push_back(v);}};
        for(auto& c:g.checks) include(c.pin);
        for(auto& p:g.ports) if(!p.input && p.pin>=0) {include(2*p.pin);include(2*p.pin+1);}
        for(int i=0;i<int(g.pins.size());i++) if(pos[2*i]>=0 || pos[2*i+1]>=0) {score_index[i]=pins.size();pins.push_back(i);}
        device_ids=make_unique<GPU<int>>(ids);
    }
};
#include "native_endpoints.hpp"
struct DirtyCone {
    vector<int> slots,level,edge_level;
    unique_ptr<GPU<int>> device_slots;
    unique_ptr<GPU<I>> device_edges;
    bool sparse=false, indexed=false;
    vector<unsigned char> seen;
    vector<int> queue;
    void build(const Graph& g,const Schedule& s,const vector<int>& roots,bool electrical,bool upload=true,
               bool allow_wide=false) {
        sparse=indexed=false;
        if (!roots.empty() && seen.empty()) seen.resize(2*g.pins.size());
        for (int v:queue) seen[v]=0;
        queue.clear();
        auto visit=[&](int v) {
            if (!seen[v]) {queue.push_back(v);seen[v]=1;}
        };
        for (int v:roots) visit(v);
        slots.clear();
        size_t edges=0;
        for(size_t i=0;i<queue.size();++i) {
            int v=queue[i], k=s.slot[v];
            if (k>=0) {
                slots.push_back(k);
                edges+=s.row[k+1]-s.row[k];
                // Keep the scalar diagnostic override separate from batch memory limits.
                if(!allow_wide && edges>size_t(g.base_arcs)/3 && g.base_arcs>256) return;
            }
            s.fanout(v,electrical,[&](int d,bool){visit(d);});
        }
        if(!upload) {sparse=true;return;}
        sort(slots.begin(),slots.end());
        pack(s,electrical,edges);
    }
    void pack(const Schedule& s,bool electrical,size_t edges) {
        vector<I> edge_ids;
        if(electrical) edge_ids.reserve(edges);
        if (s.graph.interleaved) {
            auto rank=[&](int k){return s.rank(s.nodes[2*k]/2,s.graph.level);};
            auto mid=lower_bound(slots.begin(),slots.end(),int(s.nodes.size()/2)-4*s.graph.cfg.buffer_capacity);
            auto less=[&](int a,int b){return rank(a)<rank(b);};
            stable_sort(mid,slots.end(),less);
            inplace_merge(slots.begin(),mid,slots.end(),less);
            level.clear();edge_level.clear();
            for (int i=0;i<int(slots.size());++i) {
                int k=slots[i];
                if(!i || rank(k)!=rank(slots[i-1])) {
                    level.push_back(i);edge_level.push_back(edge_ids.size());
                }
                if(electrical) for(I j=s.row[k];j<s.row[k+1];j++) edge_ids.push_back(j);
            }
            level.push_back(slots.size());edge_level.push_back(edge_ids.size());
        } else {
        level.resize(s.levels.size());edge_level.resize(level.size());
        size_t i=0;
        for(size_t l=0;l<level.size();l++) {
            while(i<slots.size() && slots[i]<s.levels[l]) {
                int k=slots[i++];
                if(electrical) for(I j=s.row[k];j<s.row[k+1];j++) edge_ids.push_back(j);
            }
            level[l]=i;edge_level[l]=edge_ids.size();
        }
        }
        // Retain allocation capacity across edits. All launches use the
        // current level offsets, never the high-water size of these buffers.
        GpuTnsCache::upload(device_edges,edge_ids);
        GpuTnsCache::upload(device_slots,slots);
        if(!device_slots) device_slots=make_unique<GPU<int>>(0);
        sparse=indexed=true;
    }
    void all(const Schedule& s,bool electrical) {
        slots.resize(s.nodes.size()/2);
        iota(slots.begin(),slots.end(),0);
        pack(s,electrical,s.order.size());
        sparse=false;
    }
};
struct PackedPhase {
    unique_ptr<Arrivals> saved;
    PhaseTape host;
    bool host_valid=false;
    unique_ptr<GPU<I>> paths;
    unique_ptr<GPU<I>> opposite_paths;
    unique_ptr<GPU<double>> launch_spread, capture_spread;
    bool cross_capture[2]={};
    unique_ptr<GPU<EndpointOp>> ops[2];
    unique_ptr<GPU<int>> heads[2];
    vector<int> selected[2];
    unique_ptr<GPU<I>> data[2],capture[2];
    GPU<I> edges;
    GPU<double> wire;
    PackedPhase(const Graph& g,const Schedule& s,const Clocks& clock):
        paths(make_unique<GPU<I>>(clock.paths)),edges(6*s.order.size()),wire(4*s.order.size()) {
    vector<I> packed(6 * s.order.size());
    vector<double> wires(4 * s.order.size());
#pragma omp parallel for schedule(static)
    for (int j = 0; j < int(s.order.size()); j++) {
        const auto &a = g.arcs[s.order[j]];
        I *p = &packed[6 * j];
        p[0] = a.s;
        p[1] = a.net;
        p[2] = a.t;
        p[3] = s.wave_range(a);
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
    unique_ptr<GPU<unsigned char>> changed;
    unique_ptr<GPU<int>> changed_ids;
    bool valid=false, incremental=false;
    void invalidate() { valid=false; incremental=false; }
    void edit(const vector<int>& drivers, size_t pins) {
        if (drivers.empty()) return;
        if (valid) {
            if (!changed) changed=make_unique<GPU<unsigned char>>(4*pins);
            changed->zero();
            GpuTnsCache::upload(changed_ids,drivers);
            cu(cudaError_t(dsta_mark_drivers(drivers.size(),changed_ids->p,changed->p)));
            incremental=true;
        }
        valid=false;
    }
};
void ensure_cross_paths(PackedPhase& phase_data,const Clocks& clock,const Clocks& opposite) {
    if(!phase_data.opposite_paths) phase_data.opposite_paths=make_unique<GPU<I>>(opposite.paths);
    if(!phase_data.launch_spread) {
        auto spread=[](const Clocks& c) {
            vector<double> values(c.paths.size());
            for(size_t j=0;j<values.size();j++) if(c.paths[j]>=0) {
                const auto& x=c.time(c.paths[j]);values[j]=x.at[0]-x.at[1];
            }
            return make_unique<GPU<double>>(values);
        };
        phase_data.launch_spread=spread(clock);phase_data.capture_spread=spread(opposite);
    }
}
EndpointOp check_op(const Graph& g,const Domain& dom,int phase,const Clocks& clock,const Clocks& opposite,
                    const EndpointIndex& endpoints,int j,int hold) {
    const auto& c=g.checks[j];
    const auto& cfg=g.cfg;
    bool same=clock.reachable[c.ck];
    const auto& ck=(same?clock:opposite).time(c.ck);
    double span=same?(hold?0.:dom.period):((phase==hold)?dom.fall:dom.period-dom.fall);
    EndpointOp op{c.pin,endpoints.index(c.pin),c.tab,ck.at[1-hold],span,ck.slew[1-hold],
                  cfg.gate_margin[hold][c.pin%2],INFINITY,0.};
    op.clock=c.ck;op.side=!same;
    op.capture_id=(!same && opposite.id[c.ck])?-1-opposite.id[c.ck]:clock.id[c.ck];
    const auto& pin=g.pins[c.pin/2];
    if(!hold && c.tab>=0 && pin.inst>=0 && g.tech.masters[g.inst[pin.inst].master].latch) {
        int open=c.ck^1;auto& clk=clock.reachable[open]?clock:opposite;
        if(clk.reachable[open]) {
            op.open=clk.time(open).at[1];op.window=(same?phase:1-phase)?dom.fall:dom.period-dom.fall;
        }
    }
    return op;
}
EndpointOp port_op(const Config& cfg,const Domain& dom,int phase,const Port& p,int hold,int v,int index) {
    double req=cfg.out_req;
    for(const auto& o:cfg.output_overrides) {
        istringstream patterns(o.first);string pat;
        while(patterns>>pat) if(!fnmatch(pat.c_str(),string(p.name).c_str(),0)) req=o.second;
    }
    double span=phase?dom.fall:0.;
    return {v,index,-1,hold?req:req+dom.period-span,span,0.,0.,INFINITY,0.};
}
// Share the check operands between score-only forward STA, the initial TNS
// pullback and all candidate cones. Rebuild them after a clock invalidation.
void prepare_checks(const Graph& g,const Domain& dom,int phase,const Clocks& clock,const Clocks& opposite,
                    const EndpointIndex& endpoints,PackedPhase& pack,int h) {
    if(pack.ops[h]) return;
    vector<EndpointOp> ops;
    ops.reserve(pack.data[h]?pack.selected[h].size():g.checks.size()/2);
    auto add=[&](int j) {
        auto op=check_op(g,dom,phase,clock,opposite,endpoints,j,h);
        if(op.capture_id<0) pack.cross_capture[h]=true;
        ops.push_back(op);
    };
    if(pack.data[h]) for(int j:pack.selected[h]) add(j);
    else for(int j=0;j<int(g.checks.size());j++) {
        auto& c=g.checks[j];
        if(c.hold==h && (clock.reachable[c.ck] || opposite.reachable[c.ck])) add(j);
    }
    if(dom.io) for(auto& port:g.ports) if(!port.input && port.pin>=0 && !contains(g.cfg.to,port.name))
        for(int rf=0;rf<2;rf++) {
            int v=2*port.pin+rf;
            ops.push_back(port_op(g.cfg,dom,phase,port,h,v,endpoints.index(v)));
        }
    vector<int> head(2*endpoints.pins.size(),-1);
    for(int i=int(ops.size())-1;i>=0;i--) {
        auto& op=ops[i];
        op.next=head[op.index];head[op.index]=i;
    }
    pack.heads[h]=make_unique<GPU<int>>(head);
    pack.ops[h]=make_unique<GPU<EndpointOp>>(ops);
}
void gpu_select_phase(const Graph& g,const Domain& dom,int phase,int ti,PackedPhase& pack,
                      const Clocks& clock,const Clocks& opp,const EndpointIndex& endpoints,
                      const vector<EndpointRef>& refs,bool compact,
                      const ReverseView* data,const ReverseView* base,GpuSelection& selection) {
    int n=refs.size();
    if(!n) return;
    auto& cfg=g.cfg;
    if(compact && ti==0) GpuTnsCache::upload(selection.device_refs,refs);
    for(int h=0;h<2;h++) {
        prepare_checks(g,dom,phase,clock,opp,endpoints,pack,h);
        if(!pack.ops[h]->n) continue;
        bool cross=pack.cross_capture[h];
        if(cross) ensure_cross_paths(pack,clock,opp);
        auto& v=data[h];
        CheckBank bank{v.xs,v.ys,v.zs,v.sizes,v.nx,v.ny,data[0].cols,cfg.unc[h],cfg.budgets[0],
                       cfg.budgets[1],cfg.budgets[2]};
        PickView view{pack.paths->p,cross?pack.opposite_paths->p:nullptr,v.tags,
                      cross?pack.launch_spread->p:nullptr,cross?pack.capture_spread->p:nullptr,
                      v.at,v.extra,v.slew,base[h].at,base[1-h].at,clock.depth,opp.depth,v.width,ti,compact?selection.device_refs->p:nullptr};
        cu(cudaError_t(dsta_choose_endpoint(2*n,h,pack.heads[h]->p,pack.ops[h]->p,bank,view,
                                             selection.values->p,selection.both->p)));
    }
}
void analyze(const Graph &g, const Schedule &s, const Domain &dom, int phase, Clocks &clock,
             Clocks &opposite, int K, const Bank &bank, GPU<double> &xs, GPU<double> &ys,
             GPU<double> &zs, GPU<I> &sizes, GPU<double> &caps, GPU<double> &external, GPU<I> &nodes,
             GPU<I> &row, vector<double> (&slack)[2], PhaseTape* tape, vector<Choice> (&choices)[2], int ti, PackedPhase& phase_data, ElectricalCache& cache,
             GPU<int>& dst,const EndpointIndex& endpoints,const DirtyCone& cone,const DirtyCone& download,
             bool session,GPU<double>& shifts,double* device_slack,EndpointCache& scores,bool compact_tape) {
    const auto &cfg = g.cfg;
    int n = 2 * g.pins.size(), cols = cfg.budget ? 3 : 1;
    int root = 2 * g.ports.at(g.port_map.at(dom.port)).pin + phase;
    auto& path=*phase_data.paths;
    auto& edges=phase_data.edges; auto& wire=phase_data.wire;

    bool parallel=cfg.electrical!="node", reuse=cfg.graph_slew && parallel && cache.valid;
    bool saved=session && phase_data.saved && phase_data.saved->width==K;
    bool sparse=saved && cone.sparse, indexed=cone.indexed;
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
    auto* changed=!reuse && cache.incremental ? cache.changed->p : nullptr;
    if(independent && !reuse) {
        ElectricOrder local;
        if(indexed) local.build(g,s,cache.order->rank,cone.slots);
        const auto& order=indexed?local:*cache.order;
        ElectricView ev{edges.p,wire.p,xs.p,ys.p,zs.p,sizes.p,caps.p,nodes.p,row.p,dst.p,
                        late_sl.p,early_sl.p,late_wave.p,early_wave.p,electrical.p,
                        cache.parent?cache.parent->p:nullptr,cache.order->skip->p,bank.nx,bank.ny,int(g.nets.size()),changed};
        for(size_t l=0;l+1<order.levels.size();l++) {
            int k=order.levels[l],nslot=order.levels[l+1]-k,first=order.edge_offsets[l],nedges=order.edge_offsets[l+1]-first;
            if(nslot) cu(cudaError_t(dsta_electric_level(ev,nslot,order.dev_slots->p+k,nedges,nedges?order.dev_edges->p+first:nullptr)));
        }
        if(!order.latch_edges.empty()) cu(cudaError_t(dsta_electric_level(ev,0,nullptr,order.latch_edges.size(),order.dev_latch->p)));
    }
    const auto& levels=indexed?cone.level:s.levels;
    for (size_t l = 0; l + 1 < levels.size(); l++) {
        int k=levels[l],count=levels[l+1]-k;
        auto* slots=indexed && count ? cone.device_slots->p+k:nullptr;
        auto* edge_ids=indexed && count && !reuse ? cone.device_edges->p+cone.edge_level[l]:nullptr;
        int first=indexed?0:s.row[k];
        int edge_count=indexed?cone.edge_level[l+1]-cone.edge_level[l]:s.row[k+count]-first;
        if (!count)
            continue;
        cu(cudaError_t(dsta_forward_rc(count, bank.nx, bank.ny, 2 + int(cfg.budget) + (cfg.graph_slew && parallel ? 4 : 0) + ((reuse||independent)?8:0), g.nets.size(), K,
                                       nodes.p + (indexed?0:2*k), row.p + (indexed?0:k), edges.p, wire.p, xs.p, ys.p, zs.p, sizes.p,
                                       caps.p, external.p, shifts.p, nullptr, late.p, early.p, late_sl.p,
                                       early_sl.p, ltag.p, etag.p, nullptr, nullptr, le.p, ee.p, late_wave.p,
                                       early_wave.p, electrical.p, first, edge_count, dst.p, slots, edge_ids, indexed, cache.parent?cache.parent->p:nullptr,storage->pred?storage->pred->p:nullptr, changed, nullptr)));
    }
    if (profile.enabled) { cu(cudaDeviceSynchronize()); profile.forward += seconds(wave_start)-(profile.transfers()-wave_copies); }
    if(clock.shared) {
        double clock_copies=profile.transfers();
        auto start=Clock::now();
        clock.update(g,s,electrical.p,late_sl.p,early_sl.p);
        opposite.update(g,s,electrical.p,late_sl.p,early_sl.p);
        profile.clocks+=seconds(start)-(profile.transfers()-clock_copies);
    }
    PhaseTape* device_tape=tape;
    if(compact_tape) tape=nullptr;
    bool inspect=tape || !cfg.trace_pins.empty();
    vector<double> compact;
    bool refresh=tape && sparse && download.sparse && phase_data.host_valid;
    if(!reuse && (!sparse || !phase_data.host_valid)) {
        cache.host_values.reset();
        cache.host_parent.reset();
    }
    if(tape) {
        la=move(tape->at[0]);ea=move(tape->at[1]);ls=move(tape->sl[0]);es=move(tape->sl[1]);
    }
    if(refresh) {
        const int stride=cols+3+4*K;
        GPU<double> data(download.slots.size()*size_t(stride));
        cu(cudaError_t(dsta_gather_state(download.slots.size(),cols,K,download.device_slots->p,nodes.p,late.p,early.p,
                 late_sl.p,early_sl.p,ltag.p,etag.p,le.p,ee.p,cache.parent->p,data.p)));
        auto changes=data.get();
        for(size_t i=0;i<download.slots.size();i++) {
            int v=s.nodes[2*download.slots[i]];const double* q=changes.data()+i*stride;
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
        late.get_into(la);early.get_into(ea);late_sl.get_into(ls);early_sl.get_into(es);
    } else if(!device_slack && !scores.gpu_last) {
        const auto& selected=scores.partial?scores.device_ids:endpoints.device_ids;
        GPU<double> values(selected->n*(cols+3));
        cu(cudaError_t(dsta_gather_checks(selected->n,cols,selected->p,late.p,early.p,
                                         late_sl.p,early_sl.p,values.p)));
        compact=values.get();
    }
    auto pos=[&](int v) {
        return scores.partial?scores.local[endpoints.score_index[v/2]]+v%2:endpoints.pos[v];
    };
    auto at=[&](int v,int lane){return inspect?la[size_t(cols)*v+lane]:compact[size_t(pos(v))*(cols+3)+lane];};
    auto early_at=[&](int v){return inspect?ea[v]:compact[size_t(pos(v))*(cols+3)+cols];};
    auto transition=[&](int v,int h){return inspect?(h?es[v]:ls[v]):compact[size_t(pos(v))*(cols+3)+cols+1+h];};
    cache.valid=cfg.graph_slew && parallel;
    if (tape || (!cfg.trace_pins.empty() && electrical.p)) {
        if(ti==0 && refresh && download.edge_level.back() && cache.host_values && cache.valid) {
            int count=download.edge_level.back();
            GPU<rcmodel::Result> selected(size_t(2)*count);
            cu(cudaError_t(dsta_gather_samples(count,download.device_edges->p,electrical.p,selected.p)));
            auto changes=selected.get();size_t i=0;
            for(int k:download.slots) for(I j=s.row[k];j<s.row[k+1];j++)
                for(int h=0;h<2;h++) (*cache.host_values)[2*j+h]=changes[i++];
        } else if(!cache.valid || !cache.host_values) {
            GPU<rcmodel::Result> values(2*s.order.size());
            cu(cudaError_t(dsta_sample_values(s.order.size(),electrical.p,values.p)));
            if (tape && tape->samples && cache.valid) cache.host_values=tape->samples;
            else cache.host_values=make_shared<vector<rcmodel::Result>>();
            values.get_into(*cache.host_values);
        }
        if(tape) tape->samples=cache.host_values;
    }
    if(tape) {
        if(!cache.host_parent || !cache.valid) {
            if (tape->slew_parent && cache.valid) cache.host_parent=tape->slew_parent;
            else cache.host_parent=make_shared<vector<int>>();
            cache.parent->get_into(*cache.host_parent);
        }
        tape->slew_parent=cache.host_parent;
        if(storage->pred && !(refresh && download.slots.empty())) storage->pred->get_into(tape->pred);
    }
    if(device_tape) {
        for(int h=0;h<2;h++) device_tape->device[h]={nodes.p,row.p,edges.p,sizes.p,h?etag.p:ltag.p,
            wire.p,xs.p,ys.p,zs.p,caps.p,shifts.p,h?early.p:late.p,h?ee.p:le.p,h?early_sl.p:late_sl.p,
            electrical.p,cache.parent->p,K,h?1:cols,int(g.nets.size()),bank.nx,bank.ny,h,nullptr,independent?cache.order->dev_slots->p:nullptr,nullptr,nullptr,0,storage->pred?storage->pred->p:nullptr};
        device_tape->electric_levels=independent?&cache.order->levels:nullptr;
    }
    if(tape) {
        if(!refresh) {
            ltag.get_into(tape->tags[0]); etag.get_into(tape->tags[1]);
            le.get_into(tape->extra[0]); ee.get_into(tape->extra[1]);
        }
    }
    phase_data.host_valid=tape || (sparse && phase_data.host_valid);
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
    if(scores.gpu_last) {
        auto& selection=scores.selection;
        gpu_select_phase(g,dom,phase,ti,phase_data,clock,opposite,endpoints,selection.refs,scores.partial,
                         device_tape->device,device_tape->device,selection);
        if(!tape) {
            scores.elapsed+=seconds(endpoint_start);
            return;
        }
    }
    bool record=device_tape || (scores.partial && scores.winners);
    for (int hold = 0; hold < 2; hold++) {
        if(scores.partial && scores.dirty.empty()) break;
        vector<int> subset;
        unique_ptr<GPU<I>> sub_data,sub_capture;
        auto& selected=scores.partial?subset:phase_data.selected[hold];
        auto& dp_ptr=scores.partial?sub_data:phase_data.data[hold];
        auto& cp_ptr=scores.partial?sub_capture:phase_data.capture[hold];
        if(!dp_ptr) {
            vector<I> data,clk;
            auto add=[&](int j) {
                const auto &c = g.checks[j];
                if (c.hold != hold || (!clock.reachable[c.ck] && !opposite.reachable[c.ck])) return;
                selected.push_back(j);
                data.push_back(c.pin);
                I id=clock.id[c.ck];
                if(!clock.reachable[c.ck] && opposite.id[c.ck]) {
                    id=-1-opposite.id[c.ck];phase_data.cross_capture[hold]=true;
                }
                clk.push_back(id);
            };
            if(scores.partial) {
                for(int i:scores.dirty)
                    for(int k=scores.offsets[i];k<scores.offsets[i+1];k++) add(scores.checks[k]);
            } else for(int j=0;j<int(g.checks.size());j++) add(j);
            dp_ptr=make_unique<GPU<I>>(data);
            cp_ptr=make_unique<GPU<I>>(clk);
        }
        auto& dp=*dp_ptr;auto& cp=*cp_ptr;
        GPU<double> chosen(selected.size());
        GPU<int2> winners((record || !cfg.trace_pins.empty())?selected.size():0);
        if(phase_data.cross_capture[hold]) {
            ensure_cross_paths(phase_data,clock,opposite);
            cu(cudaError_t(dsta_choose_phases(selected.size(), K, clock.depth, hold?1:cols, hold?cols:1, !hold, dp.p,
                cp.p,path.p,hold?etag.p:ltag.p,hold?early.p:late.p,hold?late.p:early.p,
                hold?ee.p:le.p,chosen.p,winners.p,opposite.depth,phase_data.opposite_paths->p,
                phase_data.launch_spread->p,phase_data.capture_spread->p)));
        } else cu(cudaError_t(dsta_choose_record(selected.size(), K, clock.depth, hold ? 1 : cols, hold ? cols : 1, !hold, dp.p,
                                   cp.p, path.p, hold ? etag.p : ltag.p, hold ? early.p : late.p,
                                   hold ? late.p : early.p, hold ? ee.p : le.p, chosen.p, winners.p)));
        if(device_slack) {
            prepare_checks(g,dom,phase,clock,opposite,endpoints,phase_data,hold);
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
            int slot=endpoints.index(c.pin);
            if (isfinite(endpoint_slack) && endpoint_slack<slack[hold][slot]) {
                slack[hold][slot]=endpoint_slack;
                if(record) choices[hold][slot]={ti,selected[i],expr,win[i].x,win[i].y};
            }
        }
        if (dom.io)
            for (size_t i=0;i<(scores.partial?scores.ports.size():g.ports.size());++i) {
                const auto& p=g.ports[scores.partial?scores.ports[i]:i];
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
                    int slot=endpoints.index(v);
                    if (isfinite(res) && res<slack[hold][slot]) {
                        slack[hold][slot]=res;
                        if(record) {
                            int expr=!cfg.budget ? PortData : (cfg.budgets[1]-at(v,2)<=cfg.budgets[2]-at(v,1) ? PortReg : PortInput);
                            choices[hold][slot]={ti,-1,expr};
                        }
                    }
                }
            }
    }
    if(tape) {
        tape->at[0]=move(la); tape->at[1]=move(ea); tape->sl[0]=move(ls); tape->sl[1]=move(es);
    }
    scores.elapsed+=seconds(endpoint_start);
    if (profile.enabled) { cu(cudaDeviceSynchronize()); profile.endpoint += seconds(endpoint_start)-(profile.upload+profile.download-transfer_start); }
}

#include "native_buffers.hpp"
// Geometry, topology, Liberty tables and the static device buffers survive
// between iterations. Each evaluate call specifies absolute deltas from the
// prepared nominal design. Unmodified clock cones reuse their timing samples.
struct CandidateCache;
struct Prepared {
    shared_ptr<CandidateCache> candidate_cache;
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
    vector<Jacobians> jacobians;
    uint64_t gradient_version=0;
    bool want_delta=false, previous_delta=false, device_export=false;
    vector<unique_ptr<PackedPhase>> packed;
    GPU<int> dst;
    EndpointIndex endpoints;
    EndpointCache scores;
    unique_ptr<GPU<double>> shifts;
    DirtyCone cone;
    unique_ptr<GPU<ArcUpdate>> arc_updates;
    unique_ptr<GPU<DeviceUpdate>> value_updates;
    vector<int> pending_slots;
    bool pending_electrical=false;
    bool session=false,diagnostics=false;
    vector<int> roots;
    NetNames net_index;
    map<int,array<double,4>> old_caps;
    vector<int> old_edges;
    CellEdits nominal_cells;
    Prepared(const string& def,py::list packs,py::dict config,py::dict rc,int workers,int device):
        workers(workers),device(device),tech(packs),cfg(config),g(def,tech,cfg,rc),s(g),b(tech),
        xs(b.x),ys(b.y),zs(b.z),cap(g.caps),ext(g.nets.size()),sizes(b.sizes),nodes(s.nodes),row(s.row),dst(s.dst),endpoints(g),shifts(make_unique<GPU<double>>(g.shift)) {
        jacobians.resize(workers);
        packed.resize(2*cfg.domains.size());
        if(any_of(g.arcs.begin(),g.arcs.end(),[](const Arc& a){return a.electrical_only;}) && cfg.graph_slew)
            electrical.order=make_unique<ElectricOrder>(g,s);
        ext.zero();
    }
    // Preserve RF arc identity, sensitization and clock/check topology. A
    // different logic function, pin order or timing condition requires relinking.
    static bool compatible(const Master& a,const Master& b) {
        if (a.latch || b.latch || !a.checks.empty() || !b.checks.empty() ||
            a.thresholds!=b.thresholds || a.pins.size()!=b.pins.size() ||
            a.arcs.empty() || a.arcs.size()!=b.arcs.size()) return false;
        for (size_t i=0;i<a.pins.size();++i) {
            const auto &x=a.pins[i], &y=b.pins[i];
            if (x.name!=y.name || x.output!=y.output || x.constant!=y.constant ||
                x.gate!=y.gate || x.clock_input || y.clock_input) return false;
            if (x.output) {
                if (x.function<0 || y.function<0) return false;
                const auto& fn=a.functions[x.function].code;
                if (fn!=b.functions[y.function].code ||
                    find(fn.begin(),fn.end(),Condition::Unknown)!=fn.end()) return false;
            }
        }
        for (size_t i=0;i<a.arcs.size();++i) {
            const auto &x=a.arcs[i], &y=b.arcs[i];
            if (x.a!=y.a || x.b!=y.b || x.fr!=y.fr || x.to!=y.to ||
                x.launch || y.launch || (x.enable<0)!=(y.enable<0)) return false;
            if (x.enable>=0) {
                const auto& cond=a.conditions[x.enable].code;
                if (cond!=b.conditions[y.enable].code ||
                    find(cond.begin(),cond.end(),Condition::Unknown)!=cond.end()) return false;
            }
        }
        return true;
    }

    void ensure_clocks() {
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
    }
    BufferTrial buffers;
    TnsCache tns_cache;
    ResidentReverse resident;
    GpuTnsCache gpu_tns;
    bool force_full=false,wide_edit=false,screening=false;
    void edit(const map<string,double>& loads,const map<int,double>& delays,
              const map<string,string>& resizes,const map<string,pair<int,int>>& placements,
              bool full,py::list inserts,const vector<string>& deletes) {
        force_full=full;
        BufferTrial next;
        next.deletions=deletes;
        for(auto obj:inserts) next.specs.emplace_back(py::cast<py::dict>(obj));
        if(!loads.empty() || !next.specs.empty()) net_index.build(g);
        if(next.specs==buffers.specs && next.deletions==buffers.deletions) {
            patch(loads,delays,resizes,placements,full,buffers,false);
            return;
        }
        ensure_clocks();
        buffers.exchange(g);
        try {
            next.apply(g,net_index,clocks);
            patch(loads,delays,resizes,placements,full,next,true);
        } catch(...) {
            next.exchange(g);
            buffers.exchange(g);
            throw;
        }
        buffers=move(next);
    }
    // Read-only staging for independent candidate subgraphs. Topology is
    // exchanged by BufferTrial. No nominal arc or device buffer is modified.
    struct Preview {
        unordered_map<int,Arc> arcs;
        unordered_map<int,array<double,20>> caps;
        unordered_map<int,array<double,4>> unshifted;
        vector<int> roots;
    };
    void patch(const map<string,double>& loads,const map<int,double>& delays,
               const map<string,string>& resizes,const map<string,pair<int,int>>& placements,
               bool full,const BufferTrial& trial,bool topology,Preview* preview=nullptr) {
        // Stage all user inputs and new RC trees before changing resident data.
        for(auto [e,d]:delays) {
            require(e>=0 && e<g.base_arcs+4*g.added && isfinite(d),"Invalid native arc shift");
            require(!trial.disconnected.count(g.pins[g.arcs[e].d/2].inst),"Shift on a deleted buffer");
        }
        CellEdits edits=nominal_cells, originals;
        auto target=[&](const string& name) -> CellState& {
            auto it=g.inst_map.find(name);
            require(it!=g.inst_map.end() && !trial.disconnected.count(it->second),"Unknown timing instance "+name);
            int i=it->second;
            const auto& cell=g.inst[i];
            return edits.try_emplace(i,CellState{cell.master,cell.p}).first->second;
        };
        for (const auto& [name,master]:resizes) {
            auto& cell=target(name);
            auto it=tech.index.find(master);
            require(it!=tech.index.end(),"Unknown Liberty master "+master);
            require(cell.master==it->second || compatible(tech.masters[cell.master],tech.masters[it->second]),
                    "Incompatible combinational resize "+name+" -> "+master);
            cell.master=it->second;
        }
        for (const auto& [name,xy]:placements) {
            auto& p=target(name).p;
            p.x=xy.first/g.units;
            p.y=xy.second/g.units;
        }

        struct NetPatch {
            array<double,20> params;
            vector<Arc> wires;
        };
        map<int,NetPatch> physical;
        if(topology) {
            if(!preview && buffers.deletions==trial.deletions) {
                // The same bypasses are present on both sides. Only the
                // previous and next split nets can change connectivity.
                for(int i:buffers.split_nets) physical.try_emplace(i);
                for(int i:trial.split_nets) physical.try_emplace(i);
            } else {
                for(const auto& x:buffers.saved) physical.try_emplace(x.first);
                for(const auto& x:trial.saved) physical.try_emplace(x.first);
            }
        }
        for (const auto& [i,state]:edits) {
            const auto& cell=g.inst[i];
            CellState current{cell.master,cell.p};
            auto orig=nominal_cells.count(i)?nominal_cells.at(i):current;
            if (!(state==orig)) originals.emplace(i,orig);
            if (!(current==state))
                for (int pin:cell.pins) if (pin>=0) physical.try_emplace(g.pins[pin].net);
        }

        map<int,double> deltas;
        for(const auto& [name,delta]:loads) {
            int ni=net_index.find(name);
            if(ni<0 && trial.named.count(name)) ni=trial.named.at(name);
            require(ni>=0 && !trial.dead_nets.count(ni) && isfinite(delta),"Invalid driver net or load "+name);
            deltas[ni]=delta;
        }
        for(const auto& [i,orig]:old_caps) deltas.try_emplace(i,0.);
        for(auto& [i,net]:physical) {
            net.wires.resize(2*(g.nets[i].pins.size()-1));
            if (i<g.base_nets+g.added) net.params=g.net_rc(i,net.wires.data(),&edits);
            else {
                net.params={};
                for(int k=0;k<8;k++) net.params[12+k]=tech.masters[0].thresholds[5*(k/4)+k%4];
            }
            deltas.try_emplace(i,0.);
        }
        const size_t n=g.nets.size();
        map<int,array<double,4>> original;
        vector<DeviceUpdate> loads_changed,edges_changed;
        vector<int> drivers;
        for (auto [i,delta]:deltas) {
            auto it=physical.find(i);
            bool rebuilt=it!=physical.end(), changed=rebuilt;
            for (int h=0;h<4;++h) {
                double base=rebuilt?it->second.params[h]:old_caps.count(i)?old_caps.at(i)[h]:g.caps[h*n+i];
                double remote=rebuilt?it->second.params[4+h]:g.caps[(4+h)*n+i];
                if(preview && delta!=0.) preview->unshifted[i][h]=base;
                if (!isfinite(base+delta) || base+delta<remote)
                    throw runtime_error("Negative near-end capacitance or invalid load on "+string(g.nets[i].name));
                if (delta!=0.) original[i][h]=base;
                if (base+delta!=g.caps[h*n+i] || (preview && delta!=0.)) {
                    loads_changed.push_back({I(h*n+i),base+delta});
                    changed=true;
                }
            }
            if (rebuilt) for(int h=4;h<(i>=g.base_nets?20:12);h++)
                loads_changed.push_back({I(h*n+i),it->second.params[h]});
            if (changed) drivers.push_back(g.nets[i].pins.front());
        }

        auto arc=[&](int e)->Arc& {
            if(!preview) return g.arcs[e];
            return preview->arcs.try_emplace(e,g.arcs[e]).first->second;
        };
        vector<ArcUpdate> updates;
        auto update_arc=[&](int j,const Arc& a) {
            if(preview) return;
            int e=s.order[j];
            ArcUpdate change{j,a.t,s.wave_range(a),a.wire,a.early_wire};
            if (topology && (a.t<0 || a.d/2>=g.base_pins)) {
                change.source=a.s;
                change.net=a.net;
                change.tag=a.constant_mask?INT64_MIN:g.pins[a.s/2].inst<0?-2:0;
                if(a.t<0) tie(change.scale,change.shift)=g.receiver_scale(a.s,a.d);
            }
            updates.push_back(change);
            for(auto& table:jacobians) {
                table.erase(2ULL*e);
                table.erase(2ULL*e+1);
            }
        };
        for (const auto& [i,state]:edits) {
            auto& cell=g.inst[i];
            const auto &before=tech.masters[cell.master], &after=tech.masters[state.master];
            for (int pin:cell.pins) if (pin>=0) {
                auto& p=g.pins[pin];
                if(!preview) Graph::locate(p,after.pins[p.type],state.p);
                if (!after.pins[p.type].output || cell.master==state.master) continue;
                for (int rf=0;rf<2;++rf) {
                    int k=s.slot[2*pin+rf];
                    if (k<0) continue;
                    for (int j=s.row[k];j<s.row[k+1];++j) {
                        auto& a=arc(s.order[j]);
                        auto found=find_if(before.arcs.begin(),before.arcs.end(),
                                           [&](const CellArc& x){return x.t==a.t && x.st==a.st;});
                        const auto& next=after.arcs.at(found-before.arcs.begin());
                        a.t=next.t;
                        a.st=next.st;
                    }
                }
            }
            if(preview) continue;
            cell.master=state.master;
            cell.p=state.p;
        }
        if(!preview) nominal_cells.swap(originals);
        if (topology) {
            // Disconnected rows stay allocated so all surviving arc ids stay stable.
            int root=0;
            for(auto& port:g.ports) if(port.input && port.pin>=0) {root=port.pin;break;}
            auto park=[&](int pin,int ni) {
                for(int rf=0;rf<2;rf++) {
                    int j=s.row[s.slot[2*pin+rf]];
                    auto& a=arc(s.order[j]);
                    a={2*root+rf,2*pin+rf,-1,-1,ni,false,0.,0.,false,false,true};
                    update_arc(j,a);
                }
            };
            for(auto [cell,pin]:trial.disconnected) park(pin,g.pins[pin].net);
            for(int i=0;i<max(int(buffers.specs.size()),g.added);i++) {
                int p=g.base_pins+2*i,ni=g.base_nets+i;
                if(i>=g.added) {
                    park(p,ni);
                    for(int rf=0;rf<2;rf++)
                        arc(g.base_arcs+4*i+2+rf)={2*p+rf,2*(p+1)+rf,-1,-1,ni,false,0.,0.,false,false,true};
                } else {
                    const auto& master=tech.masters[g.inst[g.base_inst+i].master];
                    for(auto& a:master.arcs)
                        arc(g.base_arcs+4*i+2+a.to)={2*p+a.fr,2*(p+1)+a.to,a.t,a.st,ni,false,0.};
                }
            }
        }
        for (const auto& [i,net]:physical) {
            // Both the driver and every sink depend on the new pi network.
            int driver=g.nets[i].pins.front();
            for (int rf=0;rf<2;++rf) {
                int k=s.slot[2*driver+rf];
                if (k>=0) for (int j=s.row[k];j<s.row[k+1];++j)
                    update_arc(j,arc(s.order[j]));
            }
            for (const auto& wire:net.wires) {
                int j=s.row[s.slot[wire.d]];
                auto& a=arc(s.order[j]);
                a=wire;
                update_arc(j,a);
            }
        }
        if(preview) {
            for(auto x:loads_changed) {
                int i=x.index%n;
                auto [it,fresh]=preview->caps.try_emplace(i);
                if(fresh) for(int h=0;h<20;h++) it->second[h]=g.caps[h*n+i];
                it->second[x.index/n]=x.value;
            }
            for(int pin:drivers) for(int rf=0;rf<2;rf++) preview->roots.push_back(2*pin+rf);
            for(auto [e,d]:delays) if(d!=0.) preview->roots.push_back(g.arcs[e].d);
            return;
        }
        if (!updates.empty()) {
            GpuTnsCache::upload(arc_updates,updates);
            for (auto& pack:packed) if (pack)
                cu(cudaError_t(dsta_update_arcs(updates.size(),arc_updates->p,pack->edges.p,pack->wire.p,
                    electrical.partial?electrical.partial->p:nullptr,
                    electrical.partial_slots?electrical.partial_slots->p:nullptr)));
        }
        auto upload=[&](const vector<DeviceUpdate>& changes,double* dest) {
            if(changes.size()<=4) {
                for(auto& x:changes) cu(cudaMemcpy(dest+x.index,&x.value,sizeof(double),cudaMemcpyHostToDevice));
            } else {
                GpuTnsCache::upload(value_updates,changes);
                cu(cudaError_t(dsta_update_values(changes.size(),value_updates->p,dest)));
            }
        };
        for (auto x:loads_changed) g.caps[x.index]=x.value;
        upload(loads_changed,cap.p);
        old_caps.swap(original);
        if (full) electrical.invalidate();
        else electrical.edit(drivers,g.pins.size());
        roots.clear();
        for (int pin:drivers) {
            roots.push_back(2*pin);
            roots.push_back(2*pin+1);
        }
        if(g.shift.empty() && !delays.empty()) {
            g.shift.resize(g.arcs.size());shifts=make_unique<GPU<double>>(g.shift);
        }
        map<int,double> changes=delays;
        for(int e:old_edges) changes.try_emplace(e,0.);
        old_edges.clear();
        for(auto [e,d]:changes) {
            if(d!=0.) old_edges.push_back(e);
            if(g.shift[e]==d) continue;
            roots.push_back(g.arcs[e].d);
            g.shift[e]=d;
            edges_changed.push_back({e,d});
        }
        upload(edges_changed,shifts->p);
        cone.sparse=cone.indexed=false;
        if(!full && !clocks.empty() && cfg.graph_slew && cfg.electrical=="edge")
            cone.build(g,s,roots,!electrical.valid,true,cfg.allow_wide_cones);

        // Topology and clock ancestry survive compatible edits. Only clock
        // values and the derived check operands depend on the changed arcs.
        bool invalidate=false;
        for(auto& c:clocks) {
            if(!cone.sparse || any_of(cone.slots.begin(),cone.slots.end(),
                    [&](int k){return c->reachable[s.nodes[2*k]];})) {
                if (!c->shared) {clocks.clear();has_falling.clear();invalidate=true;break;}
                c->ready=false;
                invalidate=true;
            }
        }
        bool clock_topology=buffers.clock_split || trial.clock_split ||
            (buffers.deletions!=trial.deletions && (buffers.clock_edit || trial.clock_edit));
        if(topology && clock_topology) {
            // Positive-unate buffers preserve the set and order of launch and
            // capture leaves. Rebuild their ancestry for common-path removal.
            clocks.clear();
            has_falling.clear();
            ensure_clocks();
            for(size_t i=0;i<packed.size();++i) if(packed[i]) {
                packed[i]->paths=make_unique<GPU<I>>(clocks[i]->paths);
                packed[i]->opposite_paths.reset();
            }
            invalidate=true;
        }
        wide_edit=!packed.empty() && packed.front() && !cone.sparse;
        scores.dirty.clear();
        if(!cone.sparse) {tns_cache.invalidate();gpu_tns.invalidate();}
        else {
            auto touch=[&](int i){ scores.touch(i); tns_cache.touch(i); gpu_tns.touch(i); };
            for(int k:cone.slots) touch(endpoints.score_index[s.nodes[2*k]/2]);
            // Launch timing flows through the data graph. A capture clock
            // changes required time without traversing the endpoint data RF.
            // Include the opposite edge for transparent-latch opening checks.
            if(invalidate) for(const auto& c:g.checks)
                if(cone.seen[c.ck] || cone.seen[c.ck^1]) touch(endpoints.score_index[c.pin/2]);
        }
        if(invalidate) for(auto& pack:packed) if(pack) {
            pack->launch_spread.reset();pack->capture_spread.reset();
            for(auto& ops:pack->ops) ops.reset();
        }
    }
    // Forward-only trials leave the host pullback tape untouched. On the
    // next gradient request gather the union from the latest device state,
    // without repropagating any of the earlier trials.
    const DirtyCone& downloads(bool tape, DirtyCone& merged) {
        if (!session) return cone;
        bool available=cone.sparse && !packed.empty() && packed.front()->host_valid;
        auto discard=[&] {
            if (pending_electrical) {
                electrical.host_values.reset();
                electrical.host_parent.reset();
            }
            pending_slots.clear();
            pending_electrical=false;
            for(auto& phase:packed) if(phase) phase->host_valid=false;
        };
        if (!available) {
            discard();
            return cone;
        }
        if (!tape) {
            pending_electrical |= !electrical.valid;
            pending_slots.insert(pending_slots.end(),cone.slots.begin(),cone.slots.end());
            // Bound bookkeeping even for arbitrarily long forward-only runs.
            if (pending_slots.size()>s.slot.size()/3) discard();
            return cone;
        }
        if (pending_slots.empty()) {
            pending_electrical=false;
            return cone;
        }
        merged.slots.swap(pending_slots);
        merged.slots.insert(merged.slots.end(),cone.slots.begin(),cone.slots.end());
        sort(merged.slots.begin(),merged.slots.end());
        merged.slots.erase(unique(merged.slots.begin(),merged.slots.end()),merged.slots.end());
        size_t edges=0;
        for(int k:merged.slots) edges+=s.row[k+1]-s.row[k];
        if (edges>s.order.size()/3) {
            discard();
            return cone;
        }
        merged.pack(s,pending_electrical || !electrical.valid,edges);
        pending_electrical=false;
        return merged;
    }
    int validate_width(int K) const {
        require(K>=0,"Invalid candidates");
        if(K==0) {
            K=int(s.launch_rf.size())+1;
        }
        if(cfg.record) require((K==1 || K==2 || K==4 || K==8 || K==16) && s.order.size()<=size_t(INT_MAX)/(K+2),
                                "Forward predecessor recording requires K=1/2/4/8/16 and 32-bit packed arc indices");

        if(K>32 && (packed.empty() || !packed.front() || !packed.front()->saved || packed.front()->saved->width!=K)) {
            size_t free=0,total=0;cu(cudaMemGetInfo(&free,&total));
            size_t labels=size_t(K)*2*g.pins.size();
            // Both lanes carry a tag and an arrival per retained label.
            if(labels>free/(2*(sizeof(I)+sizeof(double)))) throw runtime_error("Launch candidates out of memory");
        }
        return K;
    }
    py::dict evaluate(int K,const string& out,double build_seconds) {
    if(K>16 && electrical.partial) {
        electrical.partial.reset();electrical.partial_slots.reset();electrical.partial_used.reset();
    }
    auto t = Clock::now();
    auto& slack=scores.slack;
    bool backward=!cfg.objective.empty();
    bool gpu_groups=backward && cfg.reverse=="gpu_incremental";
    bool on_device=gpu_groups || (backward && cfg.reverse=="resident");
    bool compact_tape=on_device && !diagnostics;
    require(!on_device || (cfg.share_clock && cfg.graph_slew && cfg.electrical=="edge"),
            "Resident pullback requires shared graph slew and edge electrical propagation");
    if (!cone.sparse) {
        cone.indexed=false;
        tns_cache.invalidate();gpu_tns.invalidate();
        if (g.interleaved) cone.all(s,true);
    }
    DirtyCone merged;
    const auto& download=downloads((backward && !on_device) || diagnostics,merged);
    bool partial_download=download.sparse && !packed.empty() && packed.front()->host_valid;
    auto& choices=scores.choices;
    bool cache_scores=session && !force_full && cfg.trace_pins.empty();
    if(gpu_groups!=scores.gpu_last) scores.valid=false;
    scores.gpu_last=gpu_groups;
    if(cache_scores || gpu_groups)
        scores.prepare(g,endpoints,cache_scores && cone.sparse,(backward && !gpu_groups) || diagnostics,compact_tape);
    else {
        scores.valid=scores.partial=false;
        scores.evaluated=endpoints.pins.size();
        scores.elapsed=0.;
    }
    if(gpu_groups) {
        auto& sel=scores.selection;
        sel.begin(endpoints.pins.size(),scores.evaluated,scores.partial?&scores.dirty:nullptr);
        sel.refs.clear();
        for(int i=0;i<scores.evaluated;i++) {
            int j=scores.partial?scores.dirty[i]:i;
            sel.refs.push_back({j,endpoints.pins[j]});
        }
        if(!diagnostics) scores.winners=false;
    }
    vector<PhaseTape> tapes;
    vector<PackedPhase*> owners;
    if(!scores.partial && ((backward && !gpu_groups) || diagnostics))
        for(auto& v: choices) v.assign(2*endpoints.pins.size(),Choice{});
    bool score_gpu=!scores.partial && !backward && !diagnostics && cfg.trace_pins.empty() && !endpoints.pins.empty();
    GPU<double> device_slack(score_gpu?vector<double>(4*endpoints.pins.size(),INFINITY):vector<double>{});
    if(!scores.partial && (!score_gpu || !out.empty() || cache_scores)) for (auto &v : slack)
        v.assign(2 * endpoints.pins.size(), INFINITY);
    ensure_clocks();
    int phase_index=0;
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
            analyze(g,s,dom,p,clk,opp,K,b,xs,ys,zs,sizes,cap,ext,nodes,row,slack,tape,choices,phase_index++,*pack,electrical,dst,endpoints,cone,download,session,*shifts,device_slack.p,scores,compact_tape);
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
        if(out.empty() && !cache_scores) {
            GPU<double> stats(7);cu(cudaError_t(dsta_objectives(endpoints.pins.size(),device_slack.p,stats.p)));
            metrics=stats.get();
        } else {
            auto compact=device_slack.get();
            size_t width=2*endpoints.pins.size();
            for (int h=0;h<2;++h) copy_n(compact.data()+h*width,width,slack[h].begin());
        }
    }
    if(gpu_groups) {
        auto& sel=scores.selection;
        auto values=sel.finish(scores.partial);
        for(int h=0;h<2;h++) for(int i=0;i<sel.n;i++)
            copy_n(values.data()+2*(h*sel.n+i),2,slack[h].data()+2*sel.refs[i].index);
        if(!cache_scores) scores.valid=false;
    }
    if(cache_scores) metrics=scores.summarize(endpoints.pins.size());
    int count=metrics.empty()?0:int(metrics[6]);
    if(metrics.empty()) for (size_t i=0;i<endpoints.pins.size();++i) {
        if (isfinite(slack[0][2 * i]) || isfinite(slack[0][2 * i + 1]) || isfinite(slack[1][2 * i]) ||
            isfinite(slack[1][2 * i + 1]))
            count++;
    }
    for (int h = 0; h < 2; h++) {
        double wns = 0., tns = 0.;
        int rf_count = 0;
        const char *kind = h ? "hold" : "setup";
        if(metrics.empty()) for (size_t i=0;i<endpoints.pins.size();++i) {
            double worst = min({0., slack[h][2 * i], slack[h][2 * i + 1]});
            wns = min(worst, wns);
            tns += worst;
            for (int rf = 0; rf < 2; rf++)
                if (isfinite(slack[h][2 * i + rf])) {
                    rf_count++;
                    if (f.is_open())
                        f << kind << '\t' << g.name(endpoints.pins[i]) << '\t' << rf << '\t' << slack[h][2 * i + rf] << '\n';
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
        result["incremental_endpoints"]=scores.partial;
        result["evaluated_endpoint_pins"]=scores.evaluated;
        result["total_endpoint_pins"]=endpoints.pins.size();
        result["endpoint_seconds"]=scores.elapsed+seconds(export_start);
        result["scheduled_rf_pins"]=cone.sparse?cone.slots.size():s.nodes.size()/2;
        if (backward || diagnostics)
            result["downloaded_rf_pins"]=compact_tape?0:partial_download ?
                                          download.slots.size() : 2*g.pins.size();
    }
    if(diagnostics) {
        // Diagnostic-only, bitwise fingerprints of all RF states including unreachable slots.
        auto hash=[](const auto& v,size_t rows=0){
            uint64_t h=14695981039346656037ULL;
            const unsigned char* bytes=reinterpret_cast<const unsigned char*>(v.data());
            size_t count=rows?min(rows,v.size()):v.size();
            for(size_t i=0;i<count*sizeof(v[0]);i++) h=(h^bytes[i])*1099511628211ULL;
            return h;
        };
        py::list states;
        size_t n=2ULL*(g.base_pins+2*g.added);
        for(auto& t:tapes) for(int h=0;h<2;h++) states.append(py::make_tuple(
            hash(t.at[h],n*(!h && cfg.budget?3:1)),hash(t.sl[h],n),hash(t.tags[h],n*K),
            hash(t.extra[h],n*(K-1)),hash(*t.slew_parent,2*n),hash(t.pred,2*n*(K+2))));
        py::dict named;
        for(size_t i=0;i<endpoints.pins.size();i++)
            named[py::str(g.name(endpoints.pins[i]))]=py::make_tuple(
                slack[0][2*i],slack[0][2*i+1],slack[1][2*i],slack[1][2*i+1]);
        result["endpoint_slack_ps"]=named;
        result["phase_states"]=states;
        result["endpoint_states"]=py::make_tuple(hash(slack[0]),hash(slack[1]),hash(choices[0]),hash(choices[1]));
    }
    result["timing"] = timing;
    int delta=g.added-g.removed;
    result["pins"] = g.base_pins+2*delta;
    result["nets"] = g.base_nets+delta;
    result["rf_arcs"] = g.base_arcs+4*delta;
    result["endpoint_pins"] = count;
    if (session) result["rf_arc_id_limit"]=g.base_arcs+4*g.added;
    if(backward) {
        auto reverse_start=Clock::now();
        bool grouped=!on_device && session && !force_full && cfg.objective=="tns" && cfg.reverse!="gpu";
        if (grouped && cfg.reverse=="auto" && (wide_edit || tns_cache.broad())) {
            tns_cache.invalidate();
            grouped=false;
        }
        if(!grouped && session && cfg.graph_slew && cfg.reverse!="cpu" && cfg.objective=="tns" && (on_device || s.order.size()>2000000)) {
            if(!electrical.partial) {
                size_t available=0,total=0;cu(cudaMemGetInfo(&available,&total));
                size_t slots=2*s.order.size(), n=2*g.pins.size();
                size_t reserve=n*(K+3)*sizeof(double)+(s.order.size()+g.nets.size())*sizeof(double)+(256ULL<<20);
                if(on_device) reserve+=n*(sizeof(double)*2+sizeof(int)*2*clocks.size())+(s.order.size()+g.nets.size())*sizeof(double);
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
        DirtyCone reverse_order;
        ElectricOrder reverse_electric;
        bool gpu=!grouped && (on_device || cfg.reverse=="gpu" || (cfg.reverse=="auto" &&
                  cfg.objective=="tns" && s.order.size()>2000000));
        if(gpu && !on_device && g.interleaved) {
            const auto& order=cone.sparse?reverse_order:cone;
            if (cone.sparse) reverse_order.all(s,false);
            if(electrical.order) reverse_electric.build(g,s,electrical.order->rank,order.slots);
            for(auto& tape:tapes) {
                tape.timing_levels=&order.level;
                for(auto& v:tape.device) v.timing_slots=order.device_slots->p;
                if(electrical.order) {
                    tape.electric_levels=&reverse_electric.levels;
                    for(auto& v:tape.device) v.electric_slots=reverse_electric.dev_slots->p;
                }
            }
        } else for(auto& tape:tapes) tape.timing_levels=nullptr;
        bool delta=want_delta && !force_full && (gpu_groups?gpu_tns.previous_delta && gpu_tns.ready:
                     on_device?resident.previous_delta:previous_delta && grouped && tns_cache.ready);
        if(gpu_groups)
            result["gradients"]=gpu_tns.run(g,s,tapes,scores.selection.chosen->p,screening,endpoints.pins,dst.p,result,delta,device_export);
        else if(on_device)
            result["gradients"]=resident.run(g,s,K,tapes,choices,slack,endpoints.pins,result,want_delta,delta,device_export,electrical.order.get());
        else result["gradients"]=reverse_native(g,s,K,tapes,choices,slack,jacobians,endpoints.pins,
                                           endpoints.score_index,grouped?&tns_cache:nullptr,result,delta);
        if(cfg.objective=="tns") {
            if(want_delta) {
                result["gradient_reset"]=!delta;
                result["gradient_base_version"]=delta?gradient_version:0;
                result["gradient_version"]=++gradient_version;
            }
            previous_delta=want_delta && grouped;
            resident.previous_delta=want_delta && on_device && !gpu_groups;
            gpu_tns.previous_delta=want_delta && gpu_groups;
        }
        if(diagnostics) {
            py::dict gradients=result["gradients"].cast<py::dict>();
            py::list ordinals;
            for(auto obj:gradients["edge_ids"]) {
                int e=py::cast<int>(obj);
                auto& a=g.arcs[e];
                int k=s.slot[a.d],parallel=0;
                for(I j=s.row[k];j<s.row[k+1] && s.order[j]!=e;j++)
                    parallel+=g.arcs[s.order[j]].s==a.s;
                ordinals.append(parallel);
            }
            result["parallel_arc_index"]=ordinals;
        }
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
#include "native_batch.hpp"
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
    return prepared->evaluate(prepared->validate_width(K),out,seconds(start));
}

#include "native_liberty.hpp"

PYBIND11_MODULE(_native_design, m) {
    m.def("liberty", &liberty::parse);
    m.def("devices", []() {
        int n = 0;
        return cudaGetDeviceCount(&n) == cudaSuccess ? n : 0;
    });
    py::class_<Prepared>(m,"Prepared").def("evaluate_batch",&evaluate_batch).def("evaluate",[](Prepared& p,int k,const map<string,double>& loads,
                        const map<int,double>& shifts,const string& objective,bool diagnostics,bool full,const string& reverse,
                        const map<string,string>& resizes,const map<string,pair<int,int>>& placements,
                        py::list inserts,const vector<string>& deletes,const string& format) {
        require(k>=0 && (objective.empty() || objective=="wns" || objective=="tns"),"Invalid objective or candidates");
        cu(cudaSetDevice(p.device)); omp_set_num_threads(p.workers);
        require(reverse=="auto" || reverse=="cpu" || reverse=="gpu" || reverse=="resident" ||
                reverse=="gpu_incremental","Invalid reverse backend");
        require(reverse!="gpu_incremental" || objective=="tns","gpu_incremental requires objective='tns'");
        require(format=="named" || format=="indexed" || format=="delta" || format=="device","Invalid gradient_format");
        require(format!="delta" || objective=="tns","Delta gradients require objective='tns'");
        require(format!="device" || ((reverse=="resident" || reverse=="gpu_incremental") && !objective.empty() && !diagnostics),
                "Device gradients require a resident objective without diagnostics");
        p.candidate_cache.reset();
        p.device_export=format=="device";
        p.want_delta=format=="delta";
        p.cfg.indexed=format!="named";
        profile={}; p.cfg.reverse=reverse; p.cfg.objective=objective; p.session=true; p.diagnostics=diagnostics;
        k=p.validate_width(k);
        p.edit(loads,shifts,resizes,placements,full,inserts,deletes);
        if(p.cone.sparse && !p.packed.empty() && (!p.packed.front() || !p.packed.front()->saved || p.packed.front()->saved->width!=k))
            p.cone.sparse=false;
        return p.evaluate(k,"",0.);
    },py::arg("candidates"),py::arg("loads"),py::arg("edge_delays"),py::arg("objective"),
      py::arg("diagnostics"),py::arg("full"),py::arg("reverse"),py::arg("resizes")=py::dict(),
      py::arg("placements")=py::dict(),py::arg("insert_buffers")=py::list(),py::arg("delete_buffers")=py::list(),
      py::arg("gradient_format")="named");
    m.def("prepare",&prepare);
    m.def("run", &run);
}
