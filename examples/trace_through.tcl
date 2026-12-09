# Compare the default report to each input branch of a specified reconvergence.
source [file join [file dirname [info script]] native_design.tcl]
set endpoint [sta::find_pin $::env(DSTA_THROUGH_ENDPOINT)]
if {$endpoint eq "NULL"} {error "Missing endpoint"}
set rf [expr {$::env(DSTA_THROUGH_RF) ? "-fall_to" : "-rise_to"}]
foreach pin [concat {default} $::env(DSTA_THROUGH_PINS)] {
    puts "DSTA_BRANCH $pin"
    set filter {}
    if {$pin ne "default"} {set filter [list -through [sta::find_pin $pin]]}
    report_checks {*}$filter $rf $endpoint -path_delay max -group_path_count 1 -endpoint_path_count 1 -format full_clock_expanded -fields {input_pins slew capacitance} -digits 6
}
