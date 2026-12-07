# Run with DSTA_DESIGN, DSTA_SCENE, DSTA_CHECK_PORT and DSTA_EXPECT_FF.
source [file join [file dirname [info script]] native_design.tcl]
set port [lindex [get_ports $::env(DSTA_CHECK_PORT)] 0]
foreach mode {min max} {
    set actual [expr {1e15*[sta::port_ext_pin_cap $port $mode]}]
    puts "PORT_CAP $mode $actual fF"
    if {abs($actual-$::env(DSTA_EXPECT_FF))>1e-5} {
        error "Reference scene did not retain SDC load on $::env(DSTA_CHECK_PORT)"
    }
}
