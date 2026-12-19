"""Read-only audit of the staged Git tree. Use before release and after a fresh clone."""
import ast
from collections import Counter
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import posixpath
import re
import subprocess
from urllib.parse import unquote
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NET = "Simplified-Network/"
CAL = NET + "calibrated_v1/"
MAX_BYTES = 25 * 1024 * 1024
BLOCKED = {".env", "__pycache__", ".pytest_cache", "build", "node_modules", ".venv"}
BAD_SUFFIX = {".so", ".dll", ".o", ".err", ".pem", ".key", ".pyc", ".log", ".zip", ".pfx"}
SENSITIVE = re.compile(
    rb"-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----|"
    rb"\bgh[pousr]_[a-zA-Z0-9]{32,}\b|\bgithub_pat_[a-zA-Z0-9_]{30,}|"
    rb"\bAKIA[A-Z0-9]{16}\b|https?://[^/:\s]+:[^/@\s]+@|"
    rb"(?im:^\s*(?:password|api_key|auth_token|client_secret)\s*[:=]\s*[\x22\x27]\S{8,})"
)
PRIVATE_PATH = re.compile(rb"(?i:/home/[\w.-]+/|/mnt/[a-z]/Users/|[a-z]:[\\/]+Users[\\/])")


def require(test, error):
    if not test:
        raise ValueError(error)


def index():
    entries = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=ROOT)
    files = {}
    for raw in entries.split(b"\0"):
        if raw:
            header, path = raw.decode().split("\t", 1)
            mode, digest, stage = header.split()
            require(stage == "0" and mode in ("100644", "100755"), path)
            files[path] = digest
    require(len(files) == len(set(p.casefold() for p in files)), "Case collision")
    return files


def main():
    files = index()
    count = Counter()
    digests = {}
    manifests = {}
    size = 0
    biggest = (0, "")
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as git:
        for path, oid in files.items():
            p = PurePosixPath(path)
            require(not (set(p.parts) & BLOCKED) and p.suffix not in BAD_SUFFIX, path)
            require(not path.startswith((NET + "runs/", NET + "data/spec/")), path)
            git.stdin.write((oid + "\n").encode())
            git.stdin.flush()
            header = git.stdout.readline().split()
            require(header[1] == b"blob", path)
            n = int(header[2])
            require(n < MAX_BYTES, f"Large file {path}")
            data = git.stdout.read(n)
            require(len(data) == n and git.stdout.read(1) == b"\n", path)
            digests[path] = hashlib.sha256(data).hexdigest()
            size += n
            biggest = max(biggest, (n, path))
            count[p.suffix] += 1
            if p.name == "SHA256SUMS" or p.suffix == ".sha256":
                manifests[path] = data.decode().splitlines()
            if p.suffix == ".py":
                ast.parse(data.decode("utf-8-sig"), filename=path)
            if p.suffix == ".json":
                json.loads(data)
            if p.suffix == ".npz":
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    require(all(x.endswith(".npy") and "/" not in x and "\\" not in x
                                for x in z.namelist()), f"Unexpected member {path}")
                    require(z.testzip() is None, path)
            if p.suffix == ".md":
                for ref in re.findall(r"\]\(([^)\n]+)\)", data.decode("utf-8-sig")):
                    ref = unquote(ref.split("#")[0].split("?")[0].strip("<>"))
                    if not ref or "://" in ref or ref.startswith("mailto:"):
                        continue
                    target = posixpath.normpath(str(p.parent / ref))
                    require(target in files or any(f.startswith(target + "/") for f in files),
                            f"{path} links to missing {target}")
            if p.suffix in (".py", ".sh", ".sbatch", ".md", ".json", ".csv", ".toml",
                            ".html", ".cu", ".cpp", ".txt", ".cjs"):
                require(not SENSITIVE.search(data), f"Review potential credential in {path}")
                require(not PRIVATE_PATH.search(data), f"Review local path in {path}")
        git.stdin.close()
        require(git.wait() == 0, "Git could not read all objects")
    n_checks = 0
    for path, lines in manifests.items():
        for line in lines:
            sha, name = line.split(None, 1)
            rel = PurePosixPath(path).parent / name
            require(not rel.is_absolute() and ".." not in rel.parts, path)
            if str(rel) not in files and str(rel.parent) == CAL.rstrip("/"):
                rel = PurePosixPath(NET + "bsb_validation") / name
            require(digests[str(rel)] == sha, str(rel))
            n_checks += 1
    print(len(files), "tracked files,", size, "bytes. Largest", biggest)
    print("Python", count[".py"], "JSON", count[".json"], "NPZ", count[".npz"],
          "Markdown", count[".md"], "pinned checksums", n_checks)


if __name__ == "__main__":
    main()
