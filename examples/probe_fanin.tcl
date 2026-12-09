# Export bounded fanin neighborhoods with OpenSTA RF arcs and constraint masks.
source [file join [file dirname [info script]] native_design.tcl]
set root_pin [sta::find_pin $::env(DSTA_PROBE_PIN)]
if {$root_pin eq "NULL"} {error "Missing probe pin"}
set queue {}
foreach v [$root_pin vertices] {lappend queue [list $v 0]}
set seen {}
set names [open $::env(DSTA_PROBE_NAMES) w]
set data [open $::env(DSTA_PROBE_ROWS) w]
for {set i 0} {$i<[llength $queue]} {incr i} {
    lassign [lindex $queue $i] v depth
    if {[dict exists $seen $v] || $depth>$::env(DSTA_PROBE_DEPTH)} {continue}
    dict set seen $v 1
    set pin [$v pin]
    set name [get_full_name $pin]
    puts $names $name
    foreach rf {rise fall} {
        puts $data [join [list P $name $rf [get_property $pin arrival_max_$rf] [$v slew_scenes_string $rf [list $sc] max false 8]] "\t"]
    }
    set it [$v in_edge_iterator]
    while {[$it has_next]} {
        set e [$it next]
        if {[$e role] ni {wire combinational {Reg Clk to Q}}} {continue}
        set src [$e from]
        lappend queue [list $src [expr {$depth+1}]]
        foreach a [$e timing_arcs] {
            puts $data [join [list E [get_full_name [$src pin]] $name [$a from_edge_name] [$a to_edge_name] [$e sim_timing_sense] [$e is_disabled_constraint] [$e is_disabled_constant] [$e is_disabled_cond_default] [expr {1e12*[$e arc_delay $a $sc max]}]] "\t"]
        }
    }
    $it finish
}
close $names
close $data
