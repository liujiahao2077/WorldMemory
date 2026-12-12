"""Process-local native libraries for LIBERO image perturbations."""

import os
from pathlib import Path


def environment(values=None):
    result = dict(os.environ if values is None else values)
    if "WORLD_MEMORY_LIBERO_RUNTIME" not in result:
        return result
    root = Path(result["WORLD_MEMORY_LIBERO_RUNTIME"])
    native = root / "native"
    library = native / "usr/lib/x86_64-linux-gnu"
    if library.is_dir():
        result["LD_LIBRARY_PATH"] = str(library) + ":" + result.get("LD_LIBRARY_PATH", "")
        result["MAGICK_HOME"] = str(native / "usr")
        result["MAGICK_CONFIGURE_PATH"] = str(native / "etc/ImageMagick-6")
        coders = sorted(library.glob("ImageMagick-*/modules-*/coders"))
        if coders:
            result["MAGICK_CODER_MODULE_PATH"] = os.pathsep.join(map(str, coders))
    result.setdefault("OMP_NUM_THREADS", "1")
    return result
