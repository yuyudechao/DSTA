.section .rodata
.global dsta_flute_powv
.hidden dsta_flute_powv
dsta_flute_powv:
.incbin "POWV9.dat"
.byte 0
.global dsta_flute_post
.hidden dsta_flute_post
dsta_flute_post:
.incbin "POST9.dat"
.byte 0
.section .note.GNU-stack,"",@progbits
