# Load the bundled AES design for native reference measurements.
set project_root [file normalize [file join [file dirname [info script]] ..]]
if {[info exists ::env(ISPD27_ROOT)]} {set project_root $::env(ISPD27_ROOT)}
set design [file join $project_root benchmarks aes]
set ::env(PLATFORM_DIR) [file join $project_root platform asap7]
set platform $::env(PLATFORM_DIR)
source [file join $platform util liberty_suppressions.tcl]
source [file join $platform util libraries.tcl]
read_lef [file join $platform lef asap7_tech_1x_201209.lef]
foreach vt {R L SL} {
    read_lef [file join $platform lef asap7sc7p5t_28_${vt}_1x_220121a.lef]
}
foreach corner {TC BC WC} {
    foreach lib $corner_libs($corner) {read_liberty $lib}
}
read_def [file join $design input.def]
source [file join $design mcmm.tcl]
foreach corner $mcmm_corners {
    set mode $scenario_mode($corner)
    read_sdc -mode $mode $scenario_sdc($corner)
    set_mode $mode
    foreach clk [all_clocks] {
        if {![get_property $clk is_virtual]} {set_propagated_clock $clk}
    }
    define_scene $corner -mode $mode -liberty $corner_libs($corner)
}
set_scene TC
source $mcmm_rc_file
estimate_parasitics -placement
