"""Use this checkout's bundled runtime for the pursuit tools."""
from pathlib import Path
import hashlib
import os
import sys

REPO = Path(__file__).resolve().parent.parent

def activate():
    paths = [REPO/"vendor/braincell", REPO/"src",
             REPO/"Simplified-Network/calibrated_v1",
             REPO/"Simplified-Network/bsb_validation",
             REPO/"Simplified-Network/bsb_validation/acceleration",
             REPO/"Cerebellar_Temporal_Binding",
             REPO/"Simplified-Network/validation_v2",
             REPO/"Simplified-Network"]
    for p in reversed(paths):
        value=str(p)
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0,value)
    os.environ["JAX_PLATFORMS"]="cpu"
    os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
    os.environ.setdefault("OMP_NUM_THREADS","2")
    import brainstate
    brainstate.environ.set(precision=64)
    import braincell as bc
    package=Path(bc.__file__).resolve()
    if not package.is_relative_to(paths[0].resolve()):
        raise RuntimeError("已加载其他BrainCell版本。请开启新的Python进程运行仓库入口。")
    digest=hashlib.sha256()
    for p in sorted(package.parent.rglob("*.py")):
        if p.name.endswith("_test.py") or p.name.startswith("test_"):
            continue
        digest.update(p.relative_to(package.parent).as_posix().encode())
        digest.update(p.read_bytes())
    return bc,dict(source="repository_vendor",version=bc.__version__,
                   module=str(package),runtime_python_sha256=digest.hexdigest())
