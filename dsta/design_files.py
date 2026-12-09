"""Resolve standalone design manifests and legacy example directories."""
from pathlib import Path
import json


def files(design,scene):
    design = Path(design)
    manifest = design if design.is_file() else design/'design.json'
    if manifest.is_file():
        spec = json.loads(manifest.read_text())
        root = manifest.parent
        corner = spec['scenes'][scene]
        def expand(patterns):
            import glob
            found = []
            for pattern in patterns:
                items = sorted(glob.glob(str(root/pattern)))
                if not items:
                    raise ValueError(f'No files match {pattern} in {manifest}')
                found.extend(map(Path,items))
            return list(dict.fromkeys(found))
        rc = root/spec['wire_rc']
        return root/spec['def'],root/corner['sdc'],rc,expand(spec['lef']),expand(corner['liberty']),root/spec.get('platform','.')
    spec = json.loads((design/'benchmark.json').read_text())
    platform = design/spec['platform']
    corner=scene.removesuffix('_test')
    if corner not in spec['corners'] or not (design/'sdc'/f'{scene}.sdc').is_file():
        raise ValueError(f'Unknown timing scene {scene}')
    speed={'TC':'TT','BC':'FF','WC':'SS'}[corner]
    libs = sorted((platform/'lib/NLDM').glob(f'*_{speed}_*.lib*'))
    rc = design/'rc.tcl' if (design/'rc.tcl').is_file() else platform/'util/setRC.tcl'
    return (design/spec['input_def'],design/'sdc'/f'{scene}.sdc',rc,
            sorted((platform/'lef').glob('asap7sc*.lef'))+[design/p for p in spec.get('macro_lefs',[])],
            libs+[design/p for p in spec.get('macro_libs',[])],platform)
