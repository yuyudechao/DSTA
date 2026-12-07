# The harness supplies the exact endpoint and edge from an endpoint comparison.
source [file join [file dirname [info script]] native_design.tcl]
foreach mm {max min} check {setup hold} {
    set pin_name $::env(DSTA_TRACE_PIN_$check)
    set pin [sta::find_pin $pin_name]
    if {$pin eq "NULL"} {set pin [sta::find_pin [string map [list "\\" ""] $pin_name]]}
    if {$pin eq "NULL"} {error "Missing endpoint $pin_name"}
    set option [expr {$::env(DSTA_TRACE_RF_$check) ? "-fall_to" : "-rise_to"}]
    puts "DSTA_TRACE $check"
    report_checks $option $pin -path_delay $mm -group_path_count 1 -endpoint_path_count 1 -format full_clock_expanded -fields {input_pins slew capacitance fanout} -digits 6
}
