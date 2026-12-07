"""Unpack the bundled STA inputs once, preserving any local edits."""
import filecmp
import gzip
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent


def unpack(target):
    archive = target.with_name(target.name + '.gz')
    with gzip.open(archive, 'rb') as source, NamedTemporaryFile(dir=target.parent) as stage:
        shutil.copyfileobj(source, stage, length=1 << 20)
        stage.flush()
        try:
            os.link(stage.name, target)
        except FileExistsError:
            if not filecmp.cmp(stage.name, target, shallow=False):
                raise SystemExit(f'{target} differs from {archive.name}. Move the local file aside to unpack.')


def main():
    for manifest in sorted(ROOT.rglob('benchmark.json')):
        spec = json.loads(manifest.read_text())
        for key in ('input_def', 'input_verilog'):
            unpack(manifest.parent / spec[key])
        print(manifest.parent.relative_to(ROOT))


if __name__ == '__main__':
    main()
