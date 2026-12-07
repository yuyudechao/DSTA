source [file join [file dirname [info script]] tag_frontier.tcl]
# Export a data DAG per scene. Native endpoint checks supply SDC/clock anchors.
proc graph_snapshot {dir scenes} {
    file mkdir $dir
    set fp [open $dir/nodes.tsv w]
    set it [sta::vertex_iterator]
    set nodes {}
    set ports [open $dir/anchor_ports.tsv w]
    while {[$it has_next]} {
        set v [$it next]
        set id [llength $nodes]
        dict set ids $v $id
        lappend nodes $v
        set pin [$v pin]
        set term [sta::sta_to_db_pin $pin]
        set master {}
        set name {}
        set port {}
        set editable 0
        if {$term ne "NULL"} {
            set inst [$term getInst]
            set master [[$inst getMaster] getName]
            set name [$inst getName]
            set port [[$term getMTerm] getName]
            set editable [expr {![$inst isDoNotTouch] && [$inst getPlacementStatus] eq "PLACED" &&
                [$term getNet] ne "NULL" && [[$term getNet] getSigType] eq "SIGNAL"}]
        }
        if {$term eq "NULL"} {puts $ports [join [list $id [get_full_name $pin]] "\t"]}
        puts $fp [join [list [$v level] $name $master $port $editable] "\t"]
    }
    $it finish
    close $fp
    close $ports
    foreach scene $scenes {
        set_scene $scene
        sta::find_requireds
        set sc [sta::cmd_scene]
        set clocks [open [file join $dir "${scene}.clocks"] w]
        try {
            foreach clk [all_clocks] {
                # Clock::period is in seconds, independent of the Tcl display unit.
                set period_ps [format %.7g [expr {1e12 * [$clk period]}]]
                puts $clocks [join [list [get_full_name $clk] $period_ps] "\t"]
            }
        } finally {close $clocks}
        if {[info exists ::env(DSTA_TAG_FRONTIER)] && $::env(DSTA_TAG_FRONTIER) eq "1"} {tag_frontier $dir $scene $ids}
        set binary [expr {[info exists ::env(DSTA_GRAPH_IO)] && $::env(DSTA_GRAPH_IO) eq "binary"}]
        if {$binary} {
            set af [open $dir/$scene.edges.bin wb]
            set cf [open $dir/$scene.conditions w]
            set cond_ids {}
            fconfigure $af -buffersize 262144
        } else {
            set af [open $dir/$scene.edges w]
        }
        set ef [open $dir/$scene.ends w]
        set with_checks [expr {[info exists ::graph_export_checks] ||
            ([info exists ::env(DSTA_GRAPH_BOUNDARIES)] && $::env(DSTA_GRAPH_BOUNDARIES) eq "1")}]
        if {$with_checks} {set bf [open $dir/$scene.boundaries w]}
        set selectors [list {}]
        if {[info exists ::graph_both_transitions]} {
            set endpoints [sta::endpoints]
            set selectors [list [list -rise_to $endpoints] [list -fall_to $endpoints]]
        }
        set launch_checks {}
        foreach mm {max min} {
            # Count bounded by pin count per group, including positive slack.
          foreach selector $selectors {
            foreach e [find_timing_paths -scenes $scene -path_delay $mm {*}$selector -group_path_count [llength $nodes] -endpoint_path_count 1] {
                set v [lindex [[$e pin] vertices] 0]
                set rf [expr {[$e end_transition] eq "^" ? 0 : 1}]
                set p [[$e path] start_path]
                set root [lindex [[$p pin] vertices] 0]
                if {$with_checks} {
                    set cp [$e target_clk_path]
                    if {[$e is_check] && $cp ne "NULL"} {
                        set clk [lindex [[$cp pin] vertices] 0]
                        puts $bf [join [list check $mm [dict get $ids $v] $rf [dict get $ids $clk] \
                             [expr {[$cp edge] eq "^" ? 0 : 1}] [expr {1e12*[$e margin]}] [expr {1e12*[$e slack]}]] "\t"]
                    }
                    set previous [lindex [$p pins] 1]
                    if {$previous ne ""} {
                        set clk [lindex [$previous vertices] 0]
                        # The active clock edge and conditional group come
                        # from the native graph, including scan case analysis.
                        set launch_key [list $mm $root $clk [$p edge]]
                        if {![dict exists $launch_checks $launch_key]} {
                        dict set launch_checks $launch_key 1
                        set eit [$root in_edge_iterator]
                        while {[$eit has_next]} {
                            set edge [$eit next]
                            if {[$edge from] ne $clk || [$edge role] ne "Reg Clk to Q" ||
                                [$edge is_disabled_constant] || [$edge is_disabled_constraint] ||
                                [$edge is_disabled_cond_default]} {continue}
                            foreach arc [$edge timing_arcs] {
                                set out_rf [$arc to_edge_name]
                                if {$out_rf ne ([$p edge] eq "^" ? "rise" : "fall")} {continue}
                                puts $bf [join [list launch $mm [dict get $ids $root] [expr {$out_rf eq "fall"}] \
                                    [dict get $ids $clk] [expr {[$arc from_edge_name] eq "fall"}] [$edge cond] 0] "\t"]
                            }
                        }
                        $eit finish
                        }
                    }
                }
                puts $ef [join [list $mm [dict get $ids $v] $rf [expr {1e12*[$e slack]}] \
                    [dict get $ids $root] [expr {[$p edge] eq "^" ? 0 : 1}] [expr {1e12*[$p arrival]}] \
                    [expr {1e12*[[$e path] arrival]}]] "\t"]
            }
          }
        }
        close $ef
        if {$with_checks} {close $bf}
        if {$binary} {
            set nf [open $dir/$scene.loads.bin wb]
            fconfigure $nf -buffersize 262144
        } else {set nf [open $dir/$scene.loads w]}
        foreach v $nodes {
            set id [dict get $ids $v]
            set pin [$v pin]
            set net [$pin net]
            set row {}
            foreach mm {max min} {
                set cap 0.
                if {$net ne "NULL"} {set cap [expr {1e15*[$net capacitance $sc $mm]}]}
                lappend row $cap
                foreach rf {rise fall} {
                    lappend row [$v slew_scenes_string $rf [list $sc] $mm false 6]
                }
            }
            if {$binary} {puts -nonewline $nf [binary format q6 $row]} else {puts $nf [join $row "\t"]}
            set iterator [$v out_edge_iterator]
            while {[$iterator has_next]} {
                set e [$iterator next]
                set role [$e role]
                if {$role ni {wire combinational tristate_enable tristate_disable}} {continue}
                set dst [$e to]
                if {[$dst level]<=[$v level] || [$e is_disabled_loop] || [$e is_disabled_constraint] ||
                    [$e is_disabled_constant] || [$e is_disabled_cond_default] ||
                    [$e is_disabled_bidirect_inst_path] || [$e is_disabled_preset_clear]} {continue}
                set j [dict get $ids $dst]
                set sense [$e sim_timing_sense]
                set cond [$e cond]
                if {$binary && ![dict exists $cond_ids $cond]} {
                    dict set cond_ids $cond [dict size $cond_ids]
                    puts $cf $cond
                }
                foreach a [$e timing_arcs] {
                    set fr [$a from_edge_name]
                    set to [$a to_edge_name]
                    if {$fr ni {rise fall} || $to ni {rise fall}} {continue}
                    if {($sense eq "positive_unate" && $fr ne $to) || ($sense eq "negative_unate" && $fr eq $to)} {continue}
                    set source [expr {2*$id+($fr eq "fall")}]
                    set target [expr {2*$j+($to eq "fall")}]
                    set cell [expr {$role ne "wire"}]
                    set late [expr {1e12*[$e arc_delay $a $sc max]}]
                    set early [expr {1e12*[$e arc_delay $a $sc min]}]
                    if {$binary} {
                        puts -nonewline $af [binary format iiiqqi $source $target $cell $late $early [dict get $cond_ids $cond]]
                    } else {puts $af [join [list $source $target $cell $late $early $cond] "\t"]}
                }
            }
            $iterator finish
        }
        close $nf
        close $af
        if {$binary} {close $cf}
    }
}
