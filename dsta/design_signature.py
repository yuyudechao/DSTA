"""Identify the DEF, effective constraints, placement RC and timing libraries."""
import hashlib
from pathlib import Path


def input_signature(netlist, sdc, rc, lefs, libs, include_dir=None):
    paths = [netlist,sdc,rc,*sorted(lefs),*sorted(libs)]
    if 'source [file join $::env(PLATFORM_DIR) util constraints.sdc]' in sdc.read_text():
        paths.append((rc.parent if include_dir is None else include_dir)/'constraints.sdc')
    if 'source $rc_platform_file' in rc.read_text() and include_dir is not None:
        paths.append(Path(include_dir)/'setRC.tcl')
    signature = hashlib.sha256(b'dsta-def-mst-nldm-v2')
    for path in paths:
        signature.update(hashlib.sha256(path.read_bytes()).digest())
    return signature.hexdigest()


if __name__=='__main__':
    import sys
    netlist,sdc,rc,*physical = map(Path,sys.argv[1:])
    print(input_signature(netlist,sdc,rc,[p for p in physical if p.suffix=='.lef'],
                          [p for p in physical if p.suffix!='.lef']))
