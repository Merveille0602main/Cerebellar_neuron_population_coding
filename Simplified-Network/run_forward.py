"""Input fingerprints used by both full-scale simulation variants."""
from hashlib import sha256
from pathlib import Path


def _runtime_digest(root: Path) -> str:
    digest = sha256()
    for path in sorted((root / "braincell").rglob("*.py")):
        if path.name.endswith("_test.py") or path.name.startswith("test_"):
            continue
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _input_digest(spec, morphologies):
    digest = sha256()
    for path in [morphologies, spec / "manifest.json", *sorted(spec.glob("*/*.npz"))]:
        digest.update(path.name.encode())
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()
