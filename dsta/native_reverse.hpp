// Device views for the physical data-path pullback. All indices refer to one packed phase.
#pragma once
#include <cstdint>
#include "rc_waveform.hpp"
// Retain one waveform per physical RF arc for the destination-slew reduction.
struct ArcSample {
    rcmodel::Result value;
    // Wire samples use the same storage to retain the independent
    // winners for delay and receiver transition.
    union { rcmodel::Drive drive; int winners[2]; };
};
struct LocalPartial { double slew,cap,dx_delay,dx_slew,dy_delay,dy_slew; int gate; };
struct ReverseView {
    const int64_t *nodes,*row,*edges,*sizes,*tags;
    const double *wire,*xs,*ys,*zs,*caps,*shift,*at,*extra,*slew;
    const void* samples;
    const int* slew_parent;
    int width,cols,nets,nx,ny,mode;
    LocalPartial* partial;
    const int* electric_slots;
    int *partial_slots,*partial_used;int partial_capacity;
    const int* pred;
    const int* timing_slots=nullptr;
    const int* clock_parent[2]{};
    double* clock_adj[2]{};
};
struct ClockLink { int pin, parent[2]; };
struct ObjectiveSeed {
    int pin,rank,clock=-1,side=0,table=-1,common=-1,cross=-1;
    double weight,credit=0.;
};
struct GradientRow { int id; double setup,hold; };
// Packed per-group work on the device. A coordinate in [0,nets) is a
// capacitance. The remaining coordinates use nets + the original RF arc ID.
struct Pick { ObjectiveSeed seed; int phase=-1; };
struct GroupJob {
    int original,trial;
    int local[16]; // optional compact endpoint slot for this candidate
};
struct PullPhase { ReverseView base[2],local[2]; };
struct PullOverlay {
    const int *slots=nullptr,*pins=nullptr,*original=nullptr,*nets=nullptr,*dst=nullptr;
    const Pick* picks=nullptr;
    int arcs=0;
};
struct GroupTask { int lane,op; double weight; };
struct GroupPartial { int delay_parent,slew_parent,net; double dx_delay,dx_slew,dy_delay,dy_slew; };
struct GroupUpdate { GradientRow* old_rows; GradientRow* new_rows; int old_count; };
struct GroupTotals {
    double *loads,*delays,*high,*low;
    int *support,*marked,*nchanged;
    unsigned* active;
    GradientRow* prior;
    int nets,arcs;
};
struct GroupDelta { GradientRow before,after; };
extern "C" int dsta_group_offsets(int,const unsigned*,int*,int*);
extern "C" int dsta_group_pack(int,const unsigned*,const int*,const double*,int,int*,double*);
struct PullPlan {
    const PullPhase* phases;
    const Pick* picks;
    const GroupJob* jobs;
    const int *slots,*dst;
    PullOverlay overlay;
    int groups,endpoints,arcs,nets,stride,max_tasks,max_partials;
    GroupTask* tasks;
    GroupPartial* partials;
    int *index,*list,*control,*counts;
    GradientRow* table;
};
struct TrialBucket {
    int key,support[2];
    double high[2],low[2];
};
struct TrialTable {
    TrialBucket* buckets;
    GradientRow* rows;
    int *count,*retry;
    int stride;
};
extern "C" int dsta_trial_merge(int,int,const GradientRow*,const GroupUpdate*,const GroupJob*,const TrialTable*);
extern "C" int dsta_trial_finish(int,int,const TrialTable*,GroupTotals);
extern "C" int dsta_trial_scatter(int,const GradientRow*,int,int,int,double*,double*);
extern "C" int dsta_pull_schedule(const PullPlan*,int,int,int,int,void*);
extern "C" int dsta_group_commit(int,int,const GradientRow*,const GroupUpdate*,GroupTotals,
                                  int,GroupDelta*,int*);
extern "C" int dsta_clock_links(int,const ClockLink*,int*);
extern "C" int dsta_objective_seed(int,const ObjectiveSeed*,ReverseView,ReverseView,bool,double*,double*);
extern "C" int dsta_gradient_rows(int,const double*,const double*,int,int*,GradientRow*);
struct BatchState {
    double *at,*early,*extra,*early_extra,*slew,*early_slew;
    int64_t *tags,*early_tags;
    void *wave,*early_wave;
};
extern "C" int dsta_batch_samples(int,const int*,const void*,void*);
extern "C" int dsta_batch_gather(int,int,int,const int*,BatchState,BatchState);
extern "C" int dsta_batch_choose(int,int,int,int,int,int,const int64_t*,const int64_t*,const int64_t*,
    const int64_t*,const double*,const double*,const double*,double*,int,const int64_t*,const double*,const double*,const double*);
struct ReverseSeed { int pin,rank; double weight; };
extern "C" int dsta_seed(int,const ReverseSeed*,int,double*,double*);
extern "C" int dsta_reverse_level(ReverseView,int,int,int,double*,double*,double*,double*);

struct DeviceUpdate { int64_t index;double value; };
extern "C" int dsta_update_values(int,const DeviceUpdate*,double*);

struct EndpointOp {
    int pin,index,table;
    double capture,span,slew,margin,open,window;
    int clock=-1,side=0,capture_id=0,next=-1;
};
struct CheckBank {
    const double *xs,*ys,*zs;
    const int64_t* sizes;
    int nx,ny,cols;
    double unc,in_budget,out_reg,out_pi;
};
struct EndpointRef { int index,pin; };
struct PickView {
    const int64_t *path,*opposite,*tags;
    const double *source_span,*target_span,*at,*extra,*slew,*clock_at,*clock_other;
    int depth,opp_depth,width,phase;
    const EndpointRef* refs=nullptr;
};
extern "C" int dsta_choose_endpoint(int,int,const int*,const EndpointOp*,CheckBank,PickView,double*,Pick*);
extern "C" int dsta_pick_rf(int,const int*,const double*,const Pick*,Pick*);
extern "C" int dsta_score(int,int,int,const EndpointOp*,CheckBank,const double*,const double*,const double*,double*);
extern "C" int dsta_objectives(int,const double*,double*);

extern "C" int dsta_init_extra(size_t,double*,double*);
extern "C" int dsta_mark_drivers(int,const int*,unsigned char*);

struct ElectricView {
    const int64_t* arcs;const double *wire,*xs,*ys,*zs;const int64_t* sizes;const double* cap;
    const int64_t *nodes,*row;const int* dst;
    double *ls,*es;void *lw,*ew,*samples;int* parent;const unsigned char* skip;int nx,ny,nets;
    unsigned char* changed;
};
extern "C" int dsta_electric_level(ElectricView,int,const int*,int,const int64_t*);

struct BatchLevel {int start,count,first,edges;};
struct BatchPlan {
    ElectricView electric;
    BatchState state;
    const double* shift;
    const BatchLevel* levels;
    const int* slots;
    const int64_t* arc_ids;
    int budget;
};
extern "C" int dsta_batch_schedule(const BatchPlan*,int,const int*,int,void*);

// Only local electrical parameters change during compatible cell swaps.
struct ArcUpdate {
    int index, delay_table;
    int64_t slew_table;
    double late, early;
    int source=-1, net=-1;
    int64_t tag=0;
    double scale=0., shift=0.;
};
extern "C" int dsta_update_arcs(int,const ArcUpdate*,int64_t*,double*,LocalPartial*,const int*);

// Candidate connectivity uses local RF and net indices. All unchanged
// coefficients and phase tags are gathered from the resident nominal graph.
struct CandidateArc { int source,net,patch; int64_t wave_range; };
struct CandidatePatch { int delay,slew;int64_t tag;double wire[4]; };
struct CandidateNet { int id;double caps[20]; };
extern "C" int dsta_candidate_arcs(int,const int*,const CandidateArc*,const CandidatePatch*,
                                    const int64_t*,const double*,int64_t*,double*);
extern "C" int dsta_candidate_caps(int,int,const int*,const double*,int,const CandidateNet*,double*);
extern "C" int dsta_group_start(int,int,const GradientRow*,const GroupUpdate*,GroupTotals);
extern "C" int dsta_group_finalize(GroupTotals);

// Packed sparse snapshots own their storage. The CUDA consumer can use
// either absolute replacements or their difference from the nominal design.
struct SparseSource { const GradientRow* rows; int count,trial; };
struct SparseOutput { int64_t *keys,*owners;double *values,*change;int *counts;int size; };
extern "C" int dsta_sparse_pack(int,const SparseSource*,GroupTotals,SparseOutput);
extern "C" int dsta_sparse_diff(GroupTotals,GroupTotals,int,GradientRow*,int*);
