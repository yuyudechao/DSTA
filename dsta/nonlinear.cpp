// Native-anchored NLDM replay. All workspaces belong to one immutable scene.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

struct Bank {
  const int *offset;  // x start, y start, grid start, nx, ny
  const double *data;
  double value(int id, double x, double y, bool clamp = true) const {
    const int *p = offset + 5*id;
    const double *a = data+p[0], *b = data+p[1], *v = data+p[2];
    int i = std::clamp(int(std::upper_bound(a,a+p[3],x)-a)-1,0,p[3]-2);
    int j = std::clamp(int(std::upper_bound(b,b+p[4],y)-b)-1,0,p[4]-2);
    double u=(x-a[i])/(a[i+1]-a[i]), w=(y-b[j])/(b[j+1]-b[j]);
    v += i*p[4]+j;
    double l=v[0]+w*(v[1]-v[0]), r=v[p[4]]+w*(v[p[4]+1]-v[p[4]]);
    double val=l+u*(r-l);
    return clamp ? std::max(0.,val) : val;
  }
};
struct Scene {
  int n, edges, sign;
  const int *levels,*source,*dest,*inptr,*fanin,*outptr,*fanout,*id,*kind,*boundary_id;
  const double *arrival,*launch,*delay,*slew,*cap,*bd_x,*bd_y;
  Bank delays,transitions;
};
struct Work {
  Scene g;
  std::vector<uint64_t> queued, changed, edited, loaded, branched;
  std::vector<int> target,winner,branch_table,base_id,trial_winner,changed_nodes,order,rank;
  std::vector<double> at,ds,dc,d0,t0,extreme,branch_cap,base_at,base_slew,base_load;
  // Two tiers mark pending ranks in topological order. A completed call
  // drains both tiers, so the next ECO does not clear an O(graph) bitmap.
  std::vector<uint64_t> pending, nonempty_words;
  uint64_t epoch=0;
  bool committed_state=false;
  std::vector<uint64_t> shift_epoch, wire_epoch;
  std::vector<double> wire_delta, old_pole, new_pole;
  std::vector<uint64_t> slope_epoch;
  std::vector<int> probe_nodes;
  std::vector<uint64_t> probe_epoch;
  std::vector<double> probe_at,probe_ds;
  std::vector<uint64_t> cascade_epoch;
  std::vector<int> cascade_lut;
  std::vector<double> cascade_load;
  std::vector<double> trial_shift,base_shift;
  explicit Work(Scene G):g(G),queued(g.n),changed(g.n),edited(g.edges),loaded(g.n),branched(g.edges),
    target(g.edges),winner(g.n,-1),branch_table(g.edges),at(g.n),ds(g.n),dc(g.n),d0(g.edges),t0(g.edges),
    extreme(g.n,-INFINITY),branch_cap(g.edges),base_at(g.arrival,g.arrival+g.n),
    base_slew(g.n,0.),base_load(g.n/2,0.) {
    pending.resize((g.n+63)/64);
    nonempty_words.resize((pending.size()+63)/64);
    base_id.assign(g.id,g.id+g.edges);
    trial_winner.resize(g.n);
    order.resize(g.n);rank.resize(g.n);
    for(int v=0;v<g.n;++v)order[v]=v;
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return g.levels[a]<g.levels[b];});
    for(int j=0;j<g.n;++j)rank[order[j]]=j;
    for(int v=0;v<g.n;++v) {
      double best=g.launch[v];
      for(int j=g.inptr[v];j<g.inptr[v+1];++j) {
        int e=g.fanin[j],s=g.source[e],k=g.id[e],type=g.kind[e];
        double prop=g.arrival[s]+g.sign*g.delay[e];
        if(prop>best){best=prop; winner[v]=e;}
        if(k>=0) {
          double x=g.slew[s],y=g.cap[v/2];
          if(type==2 || type==3){x=g.bd_x[e]; y=g.bd_y[e];}
          d0[e]=g.delays.value(k,x,y,type!=3);
          t0[e]=type==3 ? 0. : g.transitions.value(type==2?g.boundary_id[e]:k,x,y);
        } else t0[e]=g.slew[v];
        extreme[v]=std::max(extreme[v],g.sign*t0[e]);
      }
    }
  }
};

extern "C" Work *make_scene(const Scene *g){return new Work(*g);}
extern "C" void free_scene(Work *w){delete w;}
extern "C" void stage_poles(Work *w,int n,const int *edges,const double *old,const double *next){
  if(w->slope_epoch.empty()){
    w->slope_epoch.resize(w->g.edges);
    w->old_pole.resize(w->g.edges);
    w->new_pole.resize(w->g.edges);
  }
  for(int j=0;j<n;++j){
    int e=edges[j];w->slope_epoch[e]=w->epoch+1;
    w->old_pole[e]=old[j];w->new_pole[e]=next[j];
  }
}
// Native receiver observations belong to one speculative evaluation only.
extern "C" void stage_boundary(Work *w,int n,const int *nodes,const double *at,const double *ds) {
  if(w->probe_epoch.empty()){
    w->probe_epoch.resize(w->g.n);
    w->probe_at.resize(w->g.n);w->probe_ds.resize(w->g.n);
  }
  w->probe_nodes.assign(nodes,nodes+n);
  for(int i=0;i<n;++i){
    int v=nodes[i];w->probe_epoch[v]=w->epoch+1;
    w->probe_at[v]=at[i];w->probe_ds[v]=ds[i];
  }
}
extern "C" void observe_boundary(Work *w,int n,const int *nodes,double *at,double *ds){
  for(int i=0;i<n;++i){
    int v=nodes[i];bool trial=w->changed[v]==w->epoch && w->epoch;
    at[i]=w->g.sign*((trial?w->at[v]:w->base_at[v])-w->g.arrival[v]);
    ds[i]=trial?w->ds[v]:w->base_slew[v];
  }
}
// stats: dequeued RF vertices, evaluated edges, winner flips, uncertain edges,
// changed RF vertices, changed terminal RFs, maximum queue size.
extern "C" void try_sizes(Work *w, int ne,const int *edges,const int *ids,
    int nc,const int *pins,const double *caps,int nb,const int *branches,const int *tables,const double *subcap,int nw,const int *wires,const double *wire_shift,int np,const int *end,double *delta,int64_t *stats,int commit,int strategy) {
  auto &g=w->g;
  auto gen=++w->epoch;
  w->changed_nodes.clear();
  bool dense=strategy==2 || (strategy==0 && ne+nc+nb>g.n/24);
  bool indexed=strategy==3 || (strategy==0 && !dense);
  size_t block=0, queued_count=0;
  int cursor=g.n,last=-1;
  using Key=std::pair<int,int>;
  std::priority_queue<Key,std::vector<Key>,std::greater<Key>> todo;
  auto enqueue=[&](int v){if(w->queued[v]!=gen){w->queued[v]=gen;
    if(dense){cursor=std::min(cursor,w->rank[v]);last=std::max(last,w->rank[v]);}
    else if(indexed){
      unsigned rank=w->rank[v], word=rank/64, group=word/64;
      w->pending[word]|=uint64_t(1)<<(rank%64);
      w->nonempty_words[group]|=uint64_t(1)<<(word%64);
      if(!queued_count || group<block)block=group;
      ++queued_count;
    } else todo.emplace(g.levels[v],v);}};
  for(int v:w->probe_nodes)enqueue(v);
  w->probe_nodes.clear();
  for(int i=0;i<ne;++i){
    int e=edges[i];w->edited[e]=gen;w->target[e]=ids[i];enqueue(g.dest[e]);
  }
  for(int i=0;i<nc;++i){
    int p=pins[i];
    if(w->loaded[p]!=gen){w->loaded[p]=gen;w->dc[p]=0.;}
    w->dc[p]+=caps[i];enqueue(2*p);enqueue(2*p+1);
  }
  for(int i=0;i<nb;++i){
    int e=branches[i];w->branched[e]=gen;w->branch_table[e]=tables[i];w->branch_cap[e]=subcap[i];
    enqueue(g.dest[e]);
  }
  if(nw && w->wire_epoch.empty()){
    w->wire_epoch.resize(g.edges);
    w->wire_delta.resize(g.edges);
  }
  for(int i=0;i<nw;++i){
    int e=wires[i];
    w->wire_epoch[e]=gen;
    w->wire_delta[e]=wire_shift[i];
    enqueue(g.dest[e]);
  }
  while(dense ? cursor<=last : (indexed ? queued_count!=0 : !todo.empty())){
    stats[6]=std::max<int64_t>(stats[6],indexed?queued_count:todo.size());
    int v;
    if(dense){v=w->order[cursor++];++stats[7]; if(w->queued[v]!=gen)continue;}
    else if(indexed){
      while(!w->nonempty_words[block])++block;
      size_t word=64*block+__builtin_ctzll(w->nonempty_words[block]);
      uint64_t &bits=w->pending[word];
      v=w->order[64*word+__builtin_ctzll(bits)];
      bits&=bits-1;
      if(!bits)w->nonempty_words[block]&=~(uint64_t(1)<<(word%64));
      --queued_count;
      ++stats[7];
    } else{v=todo.top().second;todo.pop();++stats[7];}
    ++stats[0];
    double best=g.launch[v],tran=-INFINITY;
    double load=w->base_load[v/2]+(w->loaded[v/2]==gen?w->dc[v/2]:0.);
    int winner=-1;
    for(int j=g.inptr[v];j<g.inptr[v+1];++j){
      ++stats[1];
      int e=g.fanin[j],s=g.source[e],type=g.kind[e];
      bool modified=w->changed[s]==gen;
      double shift=modified?w->ds[s]:w->base_slew[s];
      double at=modified?w->at[s]:w->base_at[s];
      int k=w->edited[e]==gen?w->target[e]:w->base_id[e];
      double d=g.delay[e],t=w->t0[e];
      if(k==-2){
        // Contract a noninverting buffer into the identity. Its original
        // output wire arc remains calibrated to the receiver.
        d=0.;t=g.sign*w->extreme[v]+std::max(0.,g.slew[s]+shift)-g.slew[v];
        ++stats[3];
      } else if(w->branched[e]==gen){
        // Eliminate the new noninverting buffer vertex analytically on
        // its selected RF wire edges. Retain native wire delay as anchor.
        int table=w->branch_table[e];
        double x=std::max(0.,g.slew[s]+shift),y=w->branch_cap[e];
        d+=g.delays.value(table,x,y);
        double output=g.transitions.value(table,x,y);
        if(!w->cascade_epoch.empty() && w->cascade_epoch[e]==gen){
          const int second=w->cascade_lut[e];
          d+=g.delays.value(second,output,w->cascade_load[e]);
          output=g.transitions.value(second,output,w->cascade_load[e]);
        }
        t=std::max(0.,output+g.slew[v]-g.slew[s]);
        ++stats[3];
      } else if(k>=0 && (shift!=0. || load!=0. || k!=g.id[e])){
        double x=g.slew[s]+shift,y=std::max(0.,g.cap[v/2]+load);
        if(type==2){x=g.bd_x[e]; y=std::max(0.,g.bd_y[e]+load);}
        if(type==3){x=g.bd_x[e]+shift; y=g.bd_y[e];}
        double dd=g.delays.value(k,x,y,type!=3)-w->d0[e];
        d+=(type==3?g.sign:1)*dd;
        if(type!=3)t=g.transitions.value(type==2?g.boundary_id[e]:k,x,y);
      } else if(k<0){
        t+=shift;
        if(type!=0 || shift!=0. || load!=0.)++stats[3];
      }
      if(nw && w->wire_epoch[e]==gen){
        d+=w->wire_delta[e];
        if(!w->slope_epoch.empty() && w->slope_epoch[e]==gen){
          double input=std::max(0.,g.slew[s]+shift);
          t=g.slew[v]+std::hypot(input,w->new_pole[e])-std::hypot(g.slew[s],w->old_pole[e]);
          t=std::max(0.,t);
        }
      }
      if(!w->shift_epoch.empty()){
        w->shift_epoch[e]=gen;w->trial_shift[e]=d-g.delay[e];
        if(commit)w->base_shift[e]=w->trial_shift[e];
      }
      double prop=at+g.sign*d;
      if(prop>best){best=prop;winner=e;}
      tran=std::max(tran,g.sign*t);
    }
    double ds=std::isfinite(tran)?g.sign*(tran-w->extreme[v]):0.;
    if(!w->probe_epoch.empty() && w->probe_epoch[v]==gen){
      if(std::isfinite(w->probe_at[v]))best=g.arrival[v]+g.sign*w->probe_at[v];
      if(std::isfinite(w->probe_ds[v]))ds=w->probe_ds[v];
    }
    if(winner!=w->winner[v])++stats[2];
    if(best!=w->base_at[v] || std::abs(ds-w->base_slew[v])>1.e-12 || winner!=w->winner[v]){
      w->changed_nodes.push_back(v);w->trial_winner[v]=winner;
      ++stats[4];w->changed[v]=gen;w->at[v]=best;w->ds[v]=ds;
      for(int j=g.outptr[v];j<g.outptr[v+1];++j)enqueue(g.fanout[j]);
    }
  }
  for(int i=0;i<np;++i){
    int v=end[i];
    delta[i]=std::isfinite(g.arrival[v])?g.arrival[v]-(w->changed[v]==gen?w->at[v]:w->base_at[v]):0.;
    if(w->changed[v]==gen && w->at[v]!=w->base_at[v])++stats[5];
  }
  if(commit){
    if(ne || nc)w->committed_state=true;
    for(int i=0;i<ne;++i)w->base_id[edges[i]]=ids[i];
    for(int i=0;i<nc;++i)w->base_load[pins[i]]+=caps[i];
    for(int v:w->changed_nodes){
      w->base_at[v]=w->at[v];w->base_slew[v]=w->ds[v];w->winner[v]=w->trial_winner[v];
    }
  }
}

extern "C" int trace_committed(const Work *w,int node,int capacity,int *path){
  int length=0;
  while(node>=0 && length<capacity){
    path[length++]=node;
    int edge=w->winner[node];
    node=edge<0?-1:w->g.source[edge];
  }
  return node<0?length:-length;
}

extern "C" void enable_edge_shifts(Work *w){
  w->shift_epoch.assign(w->g.edges,0);
  w->trial_shift.assign(w->g.edges,0.);
  w->base_shift.assign(w->g.edges,0.);
}
extern "C" void get_edge_shifts(const Work *w,int count,const int *edges,double *shifts){
  for(int i=0;i<count;++i){
    int e=edges[i];
    shifts[i]=w->shift_epoch[e]==w->epoch?w->trial_shift[e]:w->base_shift[e];
  }
}

// Reverse pass extracted from the gate-config kernel. Arrival and transition
// each have their own near-critical fanin set. The caller zeroes the outputs.
extern "C" void timing_adjoint(const Work *w, int np, const int *ep, const double *seed,
    double window, double *delay_adjoint, double *transition_adjoint, double *load) {
  const auto &g=w->g;
  std::vector<double> at(g.n,0.), slew(g.n,0.);
  for(int j=0;j<np;++j)at[ep[j]]+=seed[j];
  // Reconstruct the electrical operating point after a committed replay.
  std::vector<double> current_delay,current_transition;
  const double *delay=g.delay,*transition=w->t0.data();
  if(w->committed_state){
    current_delay.assign(g.delay,g.delay+g.edges);current_transition=w->t0;
    for(int e=0;e<g.edges;++e){
      int s=g.source[e],v=g.dest[e],k=w->base_id[e],type=g.kind[e];
      if(w->base_slew[s]==0. && w->base_load[v/2]==0. && k==g.id[e])continue;
      if(k<0){current_transition[e]+=w->base_slew[s];continue;}
      double x=g.slew[s]+w->base_slew[s],y=std::max(0.,g.cap[v/2]+w->base_load[v/2]);
      if(type==2){x=g.bd_x[e];y=std::max(0.,g.bd_y[e]+w->base_load[v/2]);}
      if(type==3){x=g.bd_x[e]+w->base_slew[s];y=g.bd_y[e];}
      current_delay[e]+=(type==3 ? g.sign : 1)*(g.delays.value(k,x,y,type!=3)-w->d0[e]);
      if(type!=3)current_transition[e]=g.transitions.value(type==2 ? g.boundary_id[e] : k,x,y);
    }
    delay=current_delay.data();transition=current_transition.data();
  }
  for(auto it=w->order.rbegin();it!=w->order.rend();++it){
    int v=*it;
    if((at[v]==0. && slew[v]==0.) || !std::isfinite(w->base_at[v]))continue;
    const int lo=g.inptr[v],hi=g.inptr[v+1];
    int active=0,tran_count=0;
    double extreme=w->extreme[v]+g.sign*w->base_slew[v];
    for(int i=lo;i<hi;++i){
      int e=g.fanin[i],s=g.source[e];
      active+=(w->base_at[s]+g.sign*delay[e]>=w->base_at[v]-window);
      tran_count+=(g.sign*transition[e]>=extreme-0.05);
    }
    for(int i=lo;i<hi;++i){
      int e=g.fanin[i],s=g.source[e],kind=g.kind[e],k=w->base_id[e];
      double da=active && w->base_at[s]+g.sign*delay[e]>=w->base_at[v]-window ? at[v]/active : 0.;
      double ds=tran_count && g.sign*transition[e]>=extreme-0.05 ? slew[v]/tran_count : 0.;
      delay_adjoint[e]=da;
      transition_adjoint[e]=ds;
      at[s]+=da;
      if(da==0. && ds==0.)continue;
      if(k<0){slew[s]+=ds;continue;}
      double x=g.slew[s]+w->base_slew[s],y=std::max(0.,g.cap[v/2]+w->base_load[v/2]);
      if(kind==2){x=g.bd_x[e];y=std::max(0.,g.bd_y[e]+w->base_load[v/2]);}
      if(kind==3){x=g.bd_x[e]+w->base_slew[s];y=g.bd_y[e];}
      const int t=kind==2 ? g.boundary_id[e] : k;
      const double hx=.01,hy=.001,d=w->committed_state ? g.delays.value(k,x,y,kind!=3) : w->d0[e],tr=transition[e];
      if(kind!=2) {
        double dd=(g.delays.value(k,x+hx,y,kind!=3)-d)/hx;
        slew[s]+=da*(kind==3 ? g.sign : 1)*dd;
        if(kind!=3)slew[s]+=ds*(g.transitions.value(t,x+hx,y)-tr)/hx;
      }
      if(kind!=3)load[v/2]+=(da*(g.delays.value(k,x,y+hy)-d)+ds*(g.transitions.value(t,x,y+hy)-tr))/hy;
    }
  }
}

// Slack of the least-slack path through each vertex, with per-endpoint
// native references. Competing fanins retain their actual arrival deficit.
extern "C" void vertex_headroom(const Work *w,int n,const int *end,const double *slack,double *result) {
  const auto &g=w->g;
  std::fill(result,result+g.n,std::numeric_limits<double>::infinity());
  for(int i=0;i<n;i++) result[end[i]]=std::min(result[end[i]],slack[i]);
  for(auto it=w->order.rbegin();it!=w->order.rend();++it) {
    int v=*it;
    if(!std::isfinite(result[v]) || !std::isfinite(w->base_at[v])) continue;
    for(int j=g.inptr[v];j<g.inptr[v+1];++j) {
      int e=g.fanin[j],s=g.source[e];
      double delay=g.delay[e]+(w->base_shift.empty()?0.:w->base_shift[e]);
      double deficit=std::max(0.,w->base_at[v]-w->base_at[s]-g.sign*delay);
      result[s]=std::min(result[s],result[v]+deficit);
    }
  }
}

extern "C" void receiver_slews(const Work *w,int n,const int *vertices,double *values) {
  for(int i=0;i<n;++i) {
    int v=vertices[i];
    values[i]=w->g.slew[v]+(w->changed[v]==w->epoch?w->ds[v]:w->base_slew[v]);
  }
}

// The second-stage descriptor belongs to the next speculative replay only.
extern "C" void stage_cascade(Work *w,int n,const int *edges,const int *tables,const double *caps) {
  if(w->cascade_epoch.empty()){
    w->cascade_epoch.resize(w->g.edges);
    w->cascade_lut.resize(w->g.edges);
    w->cascade_load.resize(w->g.edges);
  }
  for(int i=0;i<n;++i){
    int e=edges[i];
    w->cascade_epoch[e]=w->epoch+1;
    w->cascade_lut[e]=tables[i];
    w->cascade_load[e]=caps[i];
  }
}
