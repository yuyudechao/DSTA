"""Optional compiled input filter. The full Liberty parser also works on its own."""
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

SOURCE = Path(__file__).with_suffix('.cpp')
BINARY = SOURCE.parents[1]/'cache'/('liberty_'+sha256(SOURCE.read_bytes()).hexdigest()[:12]+'.so')


@lru_cache(maxsize=1)
def operator():
    if not BINARY.exists():
        return None
    fn = ct.CDLL(str(BINARY)).prune
    fn.argtypes = [ct.c_char_p,ct.c_size_t,ct.c_void_p]
    fn.restype = ct.c_size_t
    return fn


def compact(text):
    fn = operator()
    if fn is None:
        from .liberty_syntax import clean
        return clean(text)
    raw = text.encode()
    out = ct.create_string_buffer(len(raw)+1)
    size = fn(raw,len(raw),out)
    return ct.string_at(out,size).decode()


if __name__=='__main__':
    BINARY.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=BINARY.parent) as folder:
        lib = Path(folder)/BINARY.name
        subprocess.run(['c++','-std=c++17','-O3','-fPIC','-shared',SOURCE,'-o',lib],check=True)
        lib.replace(BINARY)
