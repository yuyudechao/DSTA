# Export only paths admitted by the native constraints. The independent root
# census also records valid native tags outside the selected endpoint paths.
proc tag_frontier {dir scene ids} {
    set roots [open $dir/$scene.tag_roots w]
    set launch [all_registers -output_pins]
    foreach port [all_inputs] {lappend launch [sta::get_port_pin $port]}
    foreach pin $launch {
        foreach v [$pin vertices] {
            foreach mm {max min} {
                foreach rf {rise fall} {
                    set it [$v path_iterator $rf $mm]
                    while {[$it has_next]} {
                        set p [$it next]
                        set tag [$p tag]
                        if {![regexp {^[0-9]+ ([^ ]+) } $tag -> s] || $s ne $scene} {continue}
                        puts $roots [join [list $mm [dict get $ids $v] $rf [expr {1e12*[$p arrival]}] $tag] "\t"]
                    }
                    $it finish
                }
            }
        }
    }
    close $roots
    set f [open $dir/$scene.tag_paths w]
    foreach mm {max min} {
        set chosen [find_timing_paths -scenes $scene -path_delay $mm -group_path_count 8 -endpoint_path_count 1 -sort_by_slack]
        set endpoints {}
        foreach end $chosen {lappend endpoints [$end pin]}
        if {![llength $endpoints]} {continue}
        # Native path enumeration can return just one launch clock at a
        # reconvergent endpoint even with endpoint_path_count > 1. Query each
        # source clock in the current SDC mode to recover admissible alternatives.
        set scopes [list {}]
        set clocks [all_clocks]
        if {[llength $clocks]>1} {
            foreach clk $clocks {lappend scopes [list -from $clk]}
        }
        set seen {}
        foreach scope $scopes {
            foreach end [find_timing_paths -scenes $scene -path_delay $mm {*}$scope -to $endpoints -group_path_count 128 -endpoint_path_count 8 -unique_paths_to_endpoint -sort_by_slack] {
                set p [$end path]
                set root [$p start_path]
                set points [get_property $end points]
                if {[[lindex $points end] pin] ne [$end pin]} {set points [lreverse $points]}
                set chain {}
                set start 0
                foreach point $points {
                    if {[$point pin] eq [$root pin]} {set start 1}
                    if {!$start} {continue}
                    set v [lindex [[$point pin] vertices] 0]
                    lappend chain [expr {2*[dict get $ids $v]+([$point edge] ne "^")}] [expr {1e12*[$point arrival]}]
                }
                set cp [$end target_clk_path]
                set capture {}
                if {$cp ne "NULL"} {set capture [$cp tag]}
                if {[llength $chain]>=4} {
                    set line [join [list $mm [expr {1e12*[$end slack]}] [$root tag] [$p tag] $capture [$end check_role] $chain] "\t"]
                    if {![dict exists $seen $line]} {dict set seen $line 1; puts $f $line}
                }
            }
        }
    }
    close $f
}
