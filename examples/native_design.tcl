# Reference measurement using the OpenSTA engine embedded in OpenROAD.
set root [file normalize [file join [file dirname [info script]] ..]]
set design [file join $root benchmarks $::env(DSTA_DESIGN)]
set scene $::env(DSTA_SCENE)
set platform [file join $root platform asap7]
set ::env(PLATFORM_DIR) $platform
source [file join $platform util liberty_suppressions.tcl]
source [file join $platform util libraries.tcl]
read_lef [file join $platform lef asap7_tech_1x_201209.lef]
foreach vt {R L SL} {
    read_lef [file join $platform lef asap7sc7p5t_28_${vt}_1x_220121a.lef]
}
set macro_lefs [lsort [glob -nocomplain [file join $design macros lef *.lef]]]
set macro_libs [lsort [glob -nocomplain [file join $design macros lib *.lib]]]
foreach lef $macro_lefs {read_lef $lef}
source [file join $design mcmm.tcl]
set lib_corner [expr {[info exists scenario_corner($scene)] ? $scenario_corner($scene) : $scene}]
set scene_libs [concat $corner_libs($lib_corner) $macro_libs]
foreach lib $scene_libs {read_liberty $lib}
set dsta_design_start [clock microseconds]
read_def [file join $design input.def]
set mode $scenario_mode($scene)
# Bind the Liberty scene before applying scene-dependent port capacitances.
set_mode $mode
define_scene $scene -mode $mode -liberty $scene_libs
set_scene $scene
read_sdc -mode $mode $scenario_sdc($scene)
set_mode $mode
foreach clk [all_clocks] {
    if {![get_property $clk is_virtual]} {set_propagated_clock $clk}
}
set ::env(CORNERS) [list $scene]
source $mcmm_rc_file
# Apply electrical boundary experiments before reducing the RC trees.
if {[info exists ::env(DSTA_REFERENCE_OUTPUT_FF)]} {set_load $::env(DSTA_REFERENCE_OUTPUT_FF) [all_outputs]}
if {[info exists ::env(DSTA_REFERENCE_INPUT_PS)]} {set_input_transition $::env(DSTA_REFERENCE_INPUT_PS) [all_inputs -no_clocks]}
estimate_parasitics -placement
set trial baseline
if {[info exists ::env(DSTA_TRIAL)]} {
    set trial $::env(DSTA_TRIAL)
    switch -- $trial {
        baseline {}
        input_slew_12ps {set_input_transition 12 [all_inputs -no_clocks]}
        output_plus_2ff {set_load 2 [all_outputs]}
        clock_branch_plus_5ps {
            sta::find_requireds
            read_sdf -scene $scene [file join $root examples clock_branch_plus_5ps.sdf]
        }
        default {error "Unknown electrical trial $trial"}
    }
}
if {[info exists ::env(DSTA_REFERENCE_SDF)]} {
    sta::find_requireds
    read_sdf -scene $scene $::env(DSTA_REFERENCE_SDF)
}
foreach key {DSTA_REFERENCE_SDF DSTA_REFERENCE_INPUT_PS DSTA_REFERENCE_OUTPUT_FF} {
    if {[info exists ::env($key)]} {append trial "/$key=$::env($key)"}
}
set sc [sta::cmd_scene]
set t0 [clock microseconds]
# Query the same endpoint summaries as DSTA. OpenSTA schedules the required work.
set sums {}
foreach mm {max min} {
    lappend sums [expr {1e12*[sta::worst_slack_scene $sc $mm]}] \
        [expr {1e12*[sta::total_negative_slack_scene_cmd $sc $mm]}]
}
puts "DSTA_DESIGN_SECONDS [expr {([clock microseconds]-$dsta_design_start)*1e-6}]"
puts "DSTA_NATIVE [expr {([clock microseconds]-$t0)*1e-6}] [join $sums { }]"
if {![info exists ::env(DSTA_LAYER_REF)] && ![info exists ::env(DSTA_ENDPOINT_REF)]} {return}
if {[info exists ::env(DSTA_LAYER_REF)] && $trial ne "baseline"} {error "Local calibration requires the nominal trial"}
set def_hash [lindex [exec sha256sum [file join $design input.def]] 0]
set sdc_hash [lindex [exec sha256sum $scenario_sdc($scene)] 0]
if {[info exists ::env(DSTA_ENDPOINT_REF)]} {
    set f [open $::env(DSTA_ENDPOINT_REF) w]
    puts $f [join [list #dsta-reference-v1 $scene $trial $def_hash $sdc_hash] "\t"]
    puts $f "check\tendpoint\trf\tslack_ps"
    foreach mm {max min} check {setup hold} {
        foreach sel {-rise_to -fall_to} {
            foreach e [find_timing_paths -scenes $scene -path_delay $mm $sel [sta::endpoints] -group_path_count 1000000 -endpoint_path_count 1] {
                set pin [$e pin]
                set term [sta::sta_to_db_pin $pin]
                set name [get_full_name $pin]
                if {$term ne "NULL"} {set name "[[$term getInst] getName]/[[$term getMTerm] getName]"}
                puts $f [join [list $check $name [expr {[$e end_transition] eq "v"}] [expr {1e12*[$e slack]}]] "\t"]
            }
        }
    }
    close $f
}
if {![info exists ::env(DSTA_LAYER_REF)]} {return}
# Export local observations on the nominal graph.
set f [open $::env(DSTA_LAYER_REF) wb]
zlib push gzip $f
set signature [exec python3 [file join $root dsta design_signature.py] [file join $design input.def] \
    $scenario_sdc($scene) $mcmm_rc_file {*}[glob [file join $platform lef asap7sc*.lef]] {*}$macro_lefs {*}$scene_libs]
puts $f [join [list DSTA_LOCAL_3 $scene $signature] "\t"]
set it [sta::vertex_iterator]
set vertices {}
set sd [open $scenario_sdc($scene)]
set design_sdc [read $sd]
close $sd
set macro_budget [expr {[string first {source [file join $::env(PLATFORM_DIR) util constraints.sdc]} $design_sdc]>=0}]
set data_ports {}
foreach port [all_inputs -no_clocks] {dict set data_ports [sta::get_port_pin $port] 1}
while {[$it has_next]} {
    set v [$it next]
    set pin [$v pin]
    set term [sta::sta_to_db_pin $pin]
    if {$term eq "NULL"} {
        set name [get_full_name $pin]
    } else {
        set name "[[$term getInst] getName]/[[$term getMTerm] getName]"
    }
    dict set ids $v [llength $vertices]
    lappend vertices $v
    set sl {}
    foreach mm {max min} {
        foreach rf {rise fall} {lappend sl [$v slew_scenes_string $rf [list $sc] $mm false 6]}
    }
    set arrival {}
    foreach mm {max min} {
        foreach rf {rise fall} {
            if {$macro_budget && $mm eq "min"} {
                # Unclocked PI tags exist in the native graph but have no hold budget.
                set val Inf
                set paths [$v path_iterator $rf $mm]
                while {[$paths has_next]} {
                    set path [$paths next]
                    if {![dict exists $data_ports [[$path start_path] pin]]} {
                        set val [expr {min($val,1e12*[$path arrival])}]
                    }
                }
                $paths finish
                lappend arrival $val
            } else {
                lappend arrival [get_property $pin arrival_${mm}_${rf}]
            }
        }
    }
    puts $f [join [list P $name {*}$sl {*}$arrival] "\t"]
}
$it finish
foreach v $vertices {
    set it [$v out_edge_iterator]
    while {[$it has_next]} {
        set e [$it next]
        if {[$e role] ni {wire combinational {Reg Clk to Q}} ||
            [$e is_disabled_loop] || [$e is_disabled_constraint] || [$e is_disabled_constant] ||
            [$e is_disabled_cond_default] || [$e is_disabled_preset_clear]} {continue}
        set sense [$e sim_timing_sense]
        foreach a [$e timing_arcs] {
            set fr [$a from_edge_name]
            set to [$a to_edge_name]
            if {$fr ni {rise fall} || $to ni {rise fall}} {continue}
            if {($sense eq "positive_unate" && $fr ne $to) || ($sense eq "negative_unate" && $fr eq $to)} {continue}
            set src [expr {2*[dict get $ids $v]+($fr eq "fall")}]
            set dst [expr {2*[dict get $ids [$e to]]+($to eq "fall")}]
            puts $f [join [list E $src $dst [expr {1e12*[$e arc_delay $a $sc max]}] \
                [expr {1e12*[$e arc_delay $a $sc min]}]] "\t"]
        }
    }
    $it finish
}
close $f
