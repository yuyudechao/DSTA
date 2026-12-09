# DSTA_ARC_FROM and DSTA_ARC_TO are exact hierarchical pin names.
source [file join [file dirname [info script]] native_design.tcl]
set_debug_level STA dmp_ceff 3
report_dcalc -from [get_pins $::env(DSTA_ARC_FROM)] -to [get_pins $::env(DSTA_ARC_TO)] -max -digits 8
