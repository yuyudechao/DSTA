// Placement RC trees. Prim-Dijkstra and rectilinear neighbors follow
// OpenROAD stt (98c6045c72), BSD-3-Clause. See licenses/OpenROAD.txt.
// Copyright (c) 2018-2026, The OpenROAD Authors.
#pragma once
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <map>
#include "flute/flute.h"
#include <tuple>
#include <vector>

namespace placement {
struct Point {
    int x, y;
    bool operator==(Point b) const { return x == b.x && y == b.y; }
};
inline int distance(Point a, Point b) { return std::abs(a.x - b.x) + std::abs(a.y - b.y); }
inline Point fork_point(Point o, Point a, Point b) {
    return {std::clamp(o.x, std::min(a.x, b.x), std::max(a.x, b.x)),
            std::clamp(o.y, std::min(a.y, b.y), std::max(a.y, b.y))};
}
// Sweep by x. Link terminals whose closed bounding rectangle contains
// no other distinct terminal. A segment maximum prunes rows hidden by
// a closer column. Equal-x pins must be queried before inserting the column.
inline std::vector<std::vector<int>> neighbors_of(const std::vector<Point>& points,
                                                  const std::vector<int>& sorted) {
    const int n = points.size();
    std::vector<std::vector<int>> neighbors(n);
    auto link = [&](int i, int j) {
        neighbors[i].push_back(j);
        neighbors[j].push_back(i);
    };
    std::vector<int> pins, ys;
    for (int i : sorted) {
        if (!pins.empty() && points[pins.back()] == points[i]) {
            link(pins.back(), i);
        } else {
            pins.push_back(i);
            ys.push_back(points[i].y);
        }
    }
    std::sort(ys.begin(), ys.end());
    ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
    std::vector<int> rows;
    for (int i : pins)
        rows.push_back(std::lower_bound(ys.begin(), ys.end(), points[i].y) - ys.begin());
    int width = 1;
    while (width < int(ys.size())) width *= 2;
    // Use column indices as keys so even INT_MIN is a valid x coordinate.
    std::vector<int> last(ys.size(), -1), peak(2 * width, -1);
    for (int first = 0, end; first < int(pins.size()); first = end) {
        end = first + 1;
        while (end < int(pins.size()) && points[pins[first]].x == points[pins[end]].x)
            ++end;
        for (int i = first; i < end; ++i) {
            const int row = rows[i];
            if (i > first) link(pins[i-1], pins[i]);
            auto visit = [&](int lo, int hi, bool ascending, int bound) {
                auto scan = [&](auto&& self, int node, int l, int r) -> void {
                    if (hi <= l || lo >= r || peak[node] <= bound) return;
                    if (r-l == 1) {
                        link(pins[i], last[l]);
                        bound = peak[node];
                        return;
                    }
                    int mid = (l+r)/2;
                    if (ascending) self(self, 2*node, l, mid);
                    self(self, 2*node+1, mid, r);
                    if (!ascending) self(self, 2*node, l, mid);
                };
                if (lo < hi) scan(scan, 1, 0, width);
            };
            visit(row, i+1 < end ? rows[i+1] : int(ys.size()), true, -1);
            visit(i > first ? rows[i-1]+1 : 0, row, false, peak[width+row]);
        }
        for (int i = first; i < end; ++i) {
            last[rows[i]] = pins[i];
            // The newest column is the maximum at all ancestors.
            for (int j = width+rows[i]; j; j /= 2) peak[j] = first;
        }
    }
    return neighbors;
}

struct Tree {
    std::vector<Point> points;
    std::vector<std::vector<int>> adjacent;
    void join(int a, int b) {
        adjacent[a].push_back(b);
        adjacent[b].push_back(a);
    }
    void move_edge(int old, int replacement, int far) {
        auto &v = adjacent[old];
        v.erase(std::find(v.begin(), v.end(), far));
        auto &w = adjacent[far];
        *std::find(w.begin(), w.end(), old) = replacement;
        adjacent[replacement].push_back(far);
    }

    // OpenROAD rejects intersecting branch bounding boxes up to degree 100.
    // At least one shared rectangle corner or a zero-length branch is benign.
    bool intersects() const {
        struct Box {int x1,y1,x2,y2;};
        std::vector<Box> boxes;
        for(int v=0;v<int(points.size());v++) for(int u:adjacent[v]) {
            if(u<=v || points[u]==points[v]) continue;
            auto a=points[v],b=points[u];
            Box r{std::min(a.x,b.x),std::min(a.y,b.y),std::max(a.x,b.x),std::max(a.y,b.y)};
            for(auto q:boxes) {
                if(r.x2<q.x1 || q.x2<r.x1 || r.y2<q.y1 || q.y2<r.y1) continue;
                bool x=r.x1==q.x1 || r.x1==q.x2 || r.x2==q.x1 || r.x2==q.x2;
                bool y=r.y1==q.y1 || r.y1==q.y2 || r.y2==q.y1 || r.y2==q.y2;
                if(!(x && y)) return true;
            }
            boxes.push_back(r);
        }
        return false;
    }
    void fallback(int n) {
        static stt::flt::Flute lut;
        std::vector<int> x(n),y(n);
        std::map<std::pair<int,int>,std::vector<int>> pins;
        for(int i=0;i<n;i++){ x[i]=points[i].x;y[i]=points[i].y;pins[{x[i],y[i]}].push_back(i); }
        auto tree=lut.flute(x,y,3);
        points.resize(n); adjacent.assign(n,{});
        std::vector<int> ids;
        for(int i=0;i<tree.branchCount();i++) {
            auto b=tree.branch[i];
            if(i<tree.deg) {
                auto& at=pins.at({b.x,b.y});
                ids.push_back(at.back()); at.pop_back();
            } else {
                ids.push_back(points.size());points.push_back({b.x,b.y});adjacent.emplace_back();
            }
        }
        for(int i=0;i<tree.deg;i++) {
            auto b=tree.branch[i];
            auto& remaining=pins.at({b.x,b.y});
            for(int id:remaining) join(ids[i],id);
            remaining.clear();
        }
        for(int i=0;i<tree.branchCount();i++) {
            int p=tree.branch[i].n;
            if(p!=i) join(ids[i],ids[p]);
        }
    }

    explicit Tree(std::vector<Point> terminals) : points(std::move(terminals)), adjacent(points.size()) {
        int n = points.size();
        if (n < 2)
            return;
        if (n == 2) {
            join(0, 1);
            return;
        }
        if (n == 3) {
            points.push_back(fork_point(points[0], points[1], points[2]));
            adjacent.emplace_back();
            for (int i = 0; i < 3; i++)
                join(i, 3);
            return;
        }
        // Tie breaks use coordinate order, independent of DEF record order.
        std::vector<int> rank(n), sorted(n);
        std::iota(sorted.begin(), sorted.end(), 0);
        std::stable_sort(sorted.begin(), sorted.end(), [&](int a, int b) {
            return std::tie(points[a].x, points[a].y) < std::tie(points[b].x, points[b].y);
        });
        for (int i = 0; i < n; i++)
            rank[sorted[i]] = i;
        auto neighbors = neighbors_of(points, sorted);
        using Edge = std::tuple<float, int, int, int, int, int>;
        std::priority_queue<Edge, std::vector<Edge>, std::greater<Edge>> heap;
        std::vector<float> best(n, INFINITY);
        std::vector<int> parent(n, -1);
        std::vector<bool> seen(n);
        heap.emplace(0, -1, rank[0], 0, -1, 0);
        while (!heap.empty()) {
            auto [cost, pr, vr, v, p, path] = heap.top();
            heap.pop();
            if (seen[v] || parent[v] != p)
                continue;
            seen[v] = true;
            if (p >= 0)
                join(p, v);
            for (int d : neighbors[v])
                if (!seen[d]) {
                    int len = distance(points[v], points[d]);
                    float w = len + .3f * path;
                    if (w <= best[d]) {
                        parent[d] = v;
                        best[d] = w;
                        heap.emplace(w, rank[v], rank[d], d, v, path + len);
                    }
                }
        }
        // Merge overlapping branches. Refresh only candidates incident on
        // an edited edge; other heap entries retain their priorities.
        using Candidate = std::tuple<int, int, int, int, int, int, int>;
        std::priority_queue<Candidate> choices;
        std::vector<int> revision(n);
        auto refresh = [&](int v) {
            ++revision[v];
            int gain = 0, a = -1, b = -1;
            Point f = points[v];
            const auto &edges = adjacent[v];
            for (int i = int(edges.size()) - 1; i >= 0; i--)
                for (int j = i - 1; j >= 0; j--) {
                    int u = edges[i], w = edges[j];
                    Point q = fork_point(points[v], points[u], points[w]);
                    int saved = distance(points[v], q);
                    if (saved > gain) {
                        gain = saved;
                        a = u;
                        b = w;
                        f = q;
                    }
                }
            if (gain)
                choices.emplace(gain, f.x, f.y, v, revision[v], a, b);
        };
        for (int v = 0; v < n; v++)
            refresh(v);
        while (!choices.empty()) {
            auto [gain, x, y, v, version, a, b] = choices.top();
            choices.pop();
            if (version != revision[v])
                continue;
            Point q{x, y};
            int f = points.size();
            if (points[a] == q)
                f = a;
            else if (points[b] == q)
                f = b;
            if (f == int(points.size())) {
                points.push_back(q);
                adjacent.emplace_back();
                revision.push_back(0);
                join(v, f);
            }
            if (a != f)
                move_edge(v, f, a);
            if (b != f)
                move_edge(v, f, b);
            refresh(v);
            refresh(a);
            refresh(b);
            if (f != a && f != b)
                refresh(f);
        }
        if(n<=100 && intersects()) fallback(n);
    }
};
} // namespace placement
