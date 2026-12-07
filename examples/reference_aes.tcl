# Only numerical endpoint observations cross the reference interface.
source [file join [file dirname [info script]] load_aes.tcl]
set dir $::env(DSTA_REFERENCE)
file mkdir $dir
set def_hash [lindex [exec sha256sum [file join $design input.def]] 0]
foreach trial {baseline output_plus_2ff input_slew_12ps} {
    foreach scene $mcmm_corners {
        set_scene $scene
        if {$trial ne "baseline"} {
            set_load [expr {$trial eq "output_plus_2ff" ? 2. : 0.}] [all_outputs]
            set_input_transition [expr {$trial eq "input_slew_12ps" ? 12. : 0.}] [all_inputs -no_clocks]
        }
        sta::find_requireds
        set f [open [file join $dir $scene.$trial.tsv] w]
        set sdc_hash [lindex [exec sha256sum $scenario_sdc($scene)] 0]
        puts $f [join [list #dsta-reference-v1 $scene $trial $def_hash $sdc_hash] "\t"]
        puts $f "check\tendpoint\trf\tslack_ps"
        foreach mm {max min} check {setup hold} {
            foreach sel {-rise_to -fall_to} {
                foreach e [find_timing_paths -scenes $scene -path_delay $mm $sel [sta::endpoints] -group_path_count 1000000 -endpoint_path_count 1] {
                    set pin [$e pin]
                    set term [sta::sta_to_db_pin $pin]
                    if {$term eq "NULL"} {
                        set name [get_full_name $pin]
                    } else {
                        set name "[[$term getInst] getName]/[[$term getMTerm] getName]"
                    }
                    puts $f [join [list $check $name [expr {[$e end_transition] eq "^" ? 0 : 1}] [expr {1e12*[$e slack]}]] "\t"]
                }
            }
        }
        close $f
    }
}
