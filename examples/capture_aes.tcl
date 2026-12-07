source [file join [file dirname [info script]] load_aes.tcl]
set graph_export_checks 1
set graph_both_transitions 1
set ::env(DSTA_GRAPH_IO) binary
source [file join [file dirname [info script]] .. tcl graph_export.tcl]
graph_snapshot $::env(DSTA_SNAPSHOT) $mcmm_corners
