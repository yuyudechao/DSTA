// Incremental hard arrival / smoothed slew replay on a fixed native graph.
#include <algorithm>
#include <cstdint>
#include <vector>

extern "C" {
struct Graph {
  int nodes;
  const int32_t *order, *in_start, *in_edge, *source, *out_start, *out_dst;
  const double *nominal, *launch, *delay, *mix, *dx, *dy, *tx, *ty;
};

int replay_dirty(const Graph *g, double sign, const double *load,
                 const double *cell, const double *transition,
                 uint8_t *dirty, double *arrival) {
  // Nominal and modified arrivals are signed (max, or negated min).
  std::copy_n(g->nominal, g->nodes, arrival);
  std::vector<double> slew(g->nodes, 0.);
  int visited = 0;
  for (int pos = 0; pos < g->nodes; ++pos) {
    const int pin = g->order[pos];
    if (!dirty[pin]) continue;
    ++visited;
    double at = g->launch[pin], tran = 0.;
    for (int j = g->in_start[pin]; j < g->in_start[pin + 1]; ++j) {
      const int edge = g->in_edge[j], src = g->source[edge];
      const double d = g->delay[edge] + g->dy[edge] * load[pin / 2] + cell[edge];
      at = std::max(at, arrival[src] + sign * (d + g->dx[edge] * slew[src]));
      tran += g->mix[edge] * (g->ty[edge] * load[pin / 2] + transition[edge] + g->tx[edge] * slew[src]);
    }
    arrival[pin] = at;
    slew[pin] = tran;
    if (at != g->nominal[pin] || tran != 0.) {
      for (int j = g->out_start[pin]; j < g->out_start[pin + 1]; ++j)
        dirty[g->out_dst[j]] = 1;
    }
  }
  return visited;
}
}
