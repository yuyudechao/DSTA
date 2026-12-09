// Convert a pruned NLDM Liberty library directly to the on-disk table layout.
// The string views below refer to the input string for the duration of one import.
#include <charconv>
namespace liberty {
using V = std::string_view;
static V trim(V s) {
    auto i = s.find_first_not_of(" \t\n\r");
    if (i == V::npos)
        return {};
    s = s.substr(i, s.find_last_not_of(" \t\n\r") - i + 1);
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"')
        s = s.substr(1, s.size() - 2);
    return s;
}
struct Node {
    V key, arg;
    int end;
};
struct Tree {
    V text;
    size_t pos = 0;
    std::vector<Node> nodes;
    explicit Tree(V s) : text(s) { group(false); }
    void white() {
        while (pos < text.size() && std::isspace((unsigned char)text[pos]))
            ++pos;
    }
    void group(bool nested) {
        while (true) {
            white();
            if (pos == text.size()) {
                require(!nested, "Truncated Liberty group");
                return;
            }
            char c = text[pos];
            if (c == '}') {
                ++pos;
                return;
            }
            if (c == ';' || c == '\\') {
                ++pos;
                continue;
            }
            size_t first = pos;
            while (pos < text.size() && (std::isalnum((unsigned char)text[pos]) || text[pos] == '_'))
                ++pos;
            require(pos > first, "Invalid Liberty token near " + std::string(text.substr(first, 32)));
            V key = text.substr(first, pos - first);
            white();
            require(pos < text.size(), "Truncated Liberty attribute");
            char delimiter = text[pos++];
            require(delimiter == ':' || delimiter == '(', "Invalid Liberty attribute");
            first = pos;
            bool quoted = false;
            int depth = 1;
            for (; pos < text.size(); pos++) {
                c = text[pos];
                if (c == '\\' && pos + 1 < text.size()) {
                    ++pos;
                    continue;
                }
                if (c == '"') {
                    quoted = !quoted;
                    continue;
                }
                if (quoted)
                    continue;
                if (delimiter == ':' && (c == ';' || c == '\n' || c == '}'))
                    break;
                if (delimiter == '(') {
                    if (c == '(')
                        ++depth;
                    else if (c == ')' && --depth == 0)
                        break;
                }
            }
            V arg = trim(text.substr(first, pos - first));
            if (pos < text.size() && text[pos] != '}')
                ++pos;
            white();
            int i = nodes.size();
            nodes.push_back({key, arg, 0});
            if (delimiter == '(' && pos < text.size() && text[pos] == '{') {
                ++pos;
                group(true);
            }
            nodes[i].end = nodes.size();
        }
    }
    int find(int n, V key) const {
        for (int i = n + 1; i < nodes[n].end; i = nodes[i].end)
            if (nodes[i].key == key)
                return i;
        return -1;
    }
    V attr(int n, V key, V fallback = {}) const {
        int i = find(n, key);
        return i < 0 ? fallback : nodes[i].arg;
    }
};
static std::vector<double> numbers(V s) {
    std::vector<double> result;
    const char *p = s.data();
    const char *end = p + s.size();
    while (p < end) {
        while (p < end && !std::isdigit((unsigned char)*p) && *p != '-' && *p != '.' && *p != '+')
            ++p;
        if (p == end)
            break;
        if (*p == '+')
            ++p;
        double v;
        auto parsed = std::from_chars(p, end, v);
        require(parsed.ec == std::errc() && parsed.ptr > p, "Invalid NLDM number");
        result.push_back(v);
        p = parsed.ptr;
    }
    return result;
}
static double number(V s) {
    auto a = numbers(s);
    require(a.size() == 1, "Invalid scalar");
    return a[0];
}
// Return the clock active level for a homogeneous AND/OR function. A
// possible inversion of the output does not change the enable check edge.
static int gate_level(V function) {
    while (!function.empty() && (function.front() == '(' || function.front() == '!' ||
                                 std::isspace((unsigned char)function.front())))
        function.remove_prefix(1);
    if (function.find_first_of("!'~^") != V::npos)
        return -1;
    bool high = function.find_first_of("&*") != V::npos, low = function.find_first_of("|+") != V::npos;
    return high != low ? int(high) : -1;
}
struct Tables {
    std::vector<int> shape;
    std::vector<double> data;
    int add(const Tree &tree, int tab, int templ, bool check, double ts, double cap) {
        V a = tree.attr(templ, "variable_1"), b = tree.attr(templ, "variable_2");
        V first = check ? "constrained_pin_transition" : "input_net_transition";
        V last = check ? "related_pin_transition" : "total_output_net_capacitance";
        auto axis = [&](V key, V type) {
            auto v = numbers(tree.attr(tab, key, tree.attr(templ, key)));
            require(v.size() >= 2 &&
                        std::adjacent_find(v.begin(), v.end(), std::greater_equal<double>()) == v.end(),
                    "Invalid NLDM axis");
            for (double &k : v)
                k *= type == "total_output_net_capacitance" ? cap : ts;
            return v;
        };
        auto x = axis("index_1", a), z = numbers(tree.attr(tab, "values"));
        std::vector<double> y;
        if (!b.empty()) {
            y = axis("index_2", b);
            require(z.size() == x.size() * y.size(), "NLDM table dimensions");
            if (a == last && b == first) {
                std::vector<double> t(z.size());
                for (size_t i = 0; i < x.size(); i++)
                    for (size_t j = 0; j < y.size(); j++)
                        t[j * x.size() + i] = z[i * y.size() + j];
                x.swap(y);
                z.swap(t);
            } else
                require(a == first && b == last, "Unsupported NLDM variable pair");
        } else {
            require(a == last && z.size() == x.size(), "Unsupported 1D NLDM table");
            y.swap(x);
            x = {0., 1.};
            auto row = z;
            z.insert(z.end(), row.begin(), row.end());
        }
        int id = shape.size() / 2;
        shape.push_back(x.size());
        shape.push_back(y.size());
        data.insert(data.end(), x.begin(), x.end());
        data.insert(data.end(), y.begin(), y.end());
        for (double v : z)
            data.push_back(v * ts);
        return id;
    }
};
static py::tuple parse(const std::string &raw, py::dict geometry) {
    Tree tree(raw);
    const auto &n = tree.nodes;
    int lib = 0;
    require(!n.empty() && n[lib].key == "library", "Expected Liberty library");
    V tu = tree.attr(lib, "time_unit"), cu = tree.attr(lib, "capacitive_load_unit");
    double ts = tu == "1ns" ? 1000. : 1.;
    require(tu == "1ns" || tu == "1ps", "Unsupported time unit");
    std::string unit(cu);
    unit.erase(std::remove_if(unit.begin(), unit.end(), ::isspace), unit.end());
    std::transform(unit.begin(), unit.end(), unit.begin(), ::tolower);
    require(unit == "1,pf" || unit == "1,ff", "Unsupported capacitance unit");
    double cap = unit == "1,pf" ? 1000. : 1.;
    std::unordered_map<V, int> templates, types;
    Tables tables;
    py::dict cells;
    for (int i = lib + 1; i < n[lib].end; i = n[i].end) {
        if (n[i].key == "lu_table_template")
            templates[n[i].arg] = i;
        if (n[i].key == "type")
            types[n[i].arg] = i;
    }
    for (int m = lib + 1; m < n[lib].end; m = n[m].end) {
        if (n[m].key != "cell")
            continue;
        py::str master(n[m].arg);
        py::dict pins, obj;
        py::list arcs, checks;
        std::vector<std::pair<int, std::vector<std::string>>> ports;
        for (int p = m + 1; p < n[m].end; p = n[p].end) {
            if (n[p].key != "pin" && n[p].key != "bus")
                continue;
            std::vector<std::string> names;
            if (n[p].key == "pin")
                names.emplace_back(n[p].arg);
            else {
                int t = types.at(tree.attr(p, "bus_type"));
                int a = number(tree.attr(t, "bit_from")), b = number(tree.attr(t, "bit_to"));
                for (int j = std::min(a, b); j <= std::max(a, b); j++)
                    names.push_back(std::string(n[p].arg) + "[" + std::to_string(j) + "]");
            }
            double nominal = number(tree.attr(p, "capacitance", "0")), delta[4] = {};
            for (int rf = 0; rf < 2; rf++) {
                std::string k = rf ? "fall_capacitance" : "rise_capacitance";
                auto values = numbers(tree.attr(p, k + "_range"));
                if (values.empty()) {
                    V v = tree.attr(p, k);
                    double x = v.empty() ? nominal : number(v);
                    values = {x, x};
                }
                require(values.size() == 2, "Invalid pin capacitance range");
                delta[rf] = (values[1] - nominal) * cap;
                delta[rf + 2] = (values[0] - nominal) * cap;
            }
            std::vector<std::string> physical;
            for (const auto &pn : names) {
                auto key = py::make_tuple(master, pn);
                if (!geometry.contains(key))
                    continue;
                py::list pt;
                pt.append(py::str(tree.attr(p, "direction")));
                pt.append(nominal * cap);
                for (double d : delta)
                    pt.append(d);
                for (auto x : geometry[key])
                    pt.append(x);
                pt.append(gate_level(tree.attr(p, "function")));
                V fn=tree.attr(p,"function");pt.append(fn=="1"?1:fn=="0"?0:-1);pt.append(string(fn));
                pins[py::str(pn)] = pt;
                physical.push_back(pn);
            }
            if (!physical.empty())
                ports.emplace_back(p, move(physical));
        }
        if (pins.empty())
            continue;
        for (auto &[p, names] : ports)
            for (int t = p + 1; t < n[p].end; t = n[t].end) {
                if (n[t].key != "timing")
                    continue;
                V typ = tree.attr(t, "timing_type", "combinational"), related = tree.attr(t, "related_pin");
                if (!pins.contains(py::str(related)))
                    continue;
                bool hold = typ.rfind("hold_", 0) == 0 || typ.rfind("removal_", 0) == 0;
                bool check = hold || typ.rfind("setup_", 0) == 0 || typ.rfind("recovery_", 0) == 0;
                bool launch = typ == "rising_edge" || typ == "falling_edge";
                if (!check && !launch && typ != "combinational" && typ != "combinational_rise" &&
                    typ != "combinational_fall")
                    continue;
                V cond = tree.attr(t, "when"), sense = tree.attr(t, "timing_sense", "non_unate");

                for (int rf = 0; rf < 2; rf++) {
                    std::string edge = rf ? "fall" : "rise";
                    int tab = tree.find(t, check ? edge + "_constraint" : "cell_" + edge);
                    if (tab < 0)
                        continue;
                    int dt = tables.add(tree, tab, templates.at(n[tab].arg), check, ts, cap);
                    if (check) {
                        for (const auto &pn : names)
                            checks.append(py::make_tuple(py::str(related), pn,
                                                         int(typ.find("falling") != V::npos), rf, int(hold),
                                                         dt, py::str(cond)));
                    } else {
                        int st = tree.find(t, edge + "_transition");
                        require(st >= 0, "Missing output transition");
                        int slew = tables.add(tree, st, templates.at(n[st].arg), false, ts, cap);
                        for (int fr = 0; fr < 2; fr++) {
                            if (launch && fr != (typ == "falling_edge"))
                                continue;
                            if (!launch && ((sense == "positive_unate" && fr != rf) ||
                                            (sense == "negative_unate" && fr == rf)))
                                continue;
                            for (const auto &pn : names)
                                arcs.append(py::make_tuple(py::str(related), pn, fr, rf, dt, slew,
                                                           int(launch), py::str(cond)));
                        }
                    }
                }
            }
        py::list thresholds;
        for (const std::string edge:{"rise","fall"}){
            thresholds.append(number(tree.attr(lib,"slew_lower_threshold_pct_"+edge,"20"))/100.);
            thresholds.append(number(tree.attr(lib,"output_threshold_pct_"+edge,"50"))/100.);
            thresholds.append(number(tree.attr(lib,"slew_upper_threshold_pct_"+edge,"80"))/100.);
            thresholds.append(number(tree.attr(lib,"slew_derate_from_library","1")));
            thresholds.append(number(tree.attr(lib,"input_threshold_pct_"+edge,"50"))/100.);
        }
        obj["thresholds"]=thresholds;
        obj["latch"]=tree.find(m,"latch")>=0;
        obj["pins"] = pins;
        obj["arcs"] = arcs;
        obj["checks"] = checks;
        cells[master] = obj;
    }
    py::array_t<int> shape({int(tables.shape.size() / 2), 2});
    std::copy(tables.shape.begin(), tables.shape.end(), shape.mutable_data());
    py::array_t<double> data(tables.data.size());
    std::copy(tables.data.begin(), tables.data.end(), data.mutable_data());
    return py::make_tuple(cells, shape, data);
}
} // namespace liberty
