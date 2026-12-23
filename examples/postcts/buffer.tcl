# Controlled variant of the already clocked, flattened Spree stress case.
set platform $::env(PLATFORM_DIR)
read_lef [file join $platform lef asap7_tech_1x_201209.lef]
read_lef [file join $platform lef asap7sc7p5t_28_R_1x_220121a.lef]
read_def ../spree/input.def
set block [ord::get_db_block]
set master [[ord::get_db] findMaster BUFx4_ASAP7_75t_R]
set count 0
# Split only data loads. Leave drivers, ports and clock connections intact.
foreach net [$block getNets] {
    if {[$net getSigType] ne "SIGNAL" || [$net getITermCount] <= 33} {continue}
    set sinks {}
    foreach term [$net getITerms] {
        if {[$term getIoType] ne "INPUT"} {continue}
        lassign [[$term getInst] getLocation] x y
        lappend sinks [list $x $y $term]
    }
    while {[llength $sinks] > 32} {
        set upper {}
        set sinks [lsort -integer -index 0 $sinks]
        for {set i 0} {$i < [llength $sinks]} {incr i 256} {
            set stripe [lsort -integer -index 1 [lrange $sinks $i [expr {$i+255}]]]
            for {set j 0} {$j < [llength $stripe]} {incr j 16} {
                set group [lrange $stripe $j [expr {$j+15}]]
                lassign [lindex $group [expr {[llength $group]/2}]] x y
                incr count
                set inst [odb::dbInst_create $block $master split_buf_$count]
                $inst setLocation $x $y
                $inst setPlacementStatus PLACED
                set branch [odb::dbNet_create $block split_net_$count]
                [$inst findITerm Y] connect $branch
                set input [$inst findITerm A]
                $input connect $net
                lappend upper [list $x $y $input]
                foreach sink $group {
                    set pin [lindex $sink 2]
                    $pin disconnect
                    $pin connect $branch
                }
            }
        }
        set sinks $upper
    }
}
puts "Data buffers inserted $count"
detailed_placement
check_placement
write_def input.def
