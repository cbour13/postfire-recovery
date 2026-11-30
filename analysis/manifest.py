"""The manifest every results folder carries (section 8 of the written plan
for the second round of analysis, kept outside the repository): the git
commit and branch, the SHA-256 of each warehouse the results came from, the
build switches, the date and the package versions.

analysis/run_all.py writes it when a run starts and again when it ends. A
results folder without a manifest, or whose warehouse hashes no longer match
the warehouses on disk, is stale and is not read.

Usage from a script:
    import manifest
    m = manifest.build({"main": WAREHOUSE}, {"harmonize_nbr": True}, note="...")
    manifest.write(RESULTS, m)
"""
import datetime
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["duckdb", "numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "lifelines",
            "pyarrow", "wildboottest"]


def sha256_of(path, chunk=1 << 20):
    """Hex SHA-256 of a file, read in 1 MB pieces."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def build(warehouses, switches, note=""):
    """warehouses: name -> path; a missing file gets sha256 None rather than an error."""
    packages = {"python": sys.version.split()[0]}
    for name in PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": git("status", "--porcelain") != "",
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "warehouses": {name: {"path": str(path),
                              "sha256": sha256_of(path) if Path(path).exists() else None}
                       for name, path in warehouses.items()},
        "switches": dict(switches),
        "packages": packages,
        "note": note,
    }


def write(folder, m):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "manifest.json"
    out.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
    return out
