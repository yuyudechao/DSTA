# Build a placed clock tree for a flattened ASAP7 gate netlist.
set platform $::env(PLATFORM_DIR)
source [file join $platform util liberty_suppressions.tcl]
read_lef [file join $platform lef asap7_tech_1x_201209.lef]
read_lef [file join $platform lef asap7sc7p5t_28_R_1x_220121a.lef]
foreach lib [lsort [glob [file join $platform lib NLDM *_RVT_TT_*.lib*]]] {
    read_liberty $lib
}
read_verilog mapped.v
link_design $::env(TOP)
read_sdc sdc/TC.sdc
initialize_floorplan -utilization 35 -aspect_ratio 1 -core_space 2 -site asap7sc7p5t
foreach layer {M4 M5} {
    make_tracks $layer -x_offset 0.012 -x_pitch 0.048 -y_offset 0.012 -y_pitch 0.048
}
source [file join $platform util setRC.tcl]
place_pins -hor_layers M4 -ver_layers M5 -min_distance 1 -min_distance_in_tracks
global_placement -density 0.58 -skip_initial_place
# The flattened Spree RAM has very high fanout. Leave data nets unbuffered there.
if {$::env(TOP) ne "system"} {
    estimate_parasitics -placement
    repair_design
}
detailed_placement
clock_tree_synthesis -buf_list BUFx4_ASAP7_75t_R -root_buf BUFx4_ASAP7_75t_R -sink_clustering_enable
detailed_placement
check_placement
report_cts
write_def input.def
