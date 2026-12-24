"""Make a patched copy of ERGT for one experiment. The reference sources are never changed.

    python experiments/prepare.py lean_inference BUILD_DIR
    PYTHONPATH=BUILD_DIR/src python ...
"""
import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare(name: str, target: Path) -> Path:
    source = ROOT / "experiments" / name
    target = Path(target).resolve()
    if target.exists():
        raise SystemExit(f"{target} already exists")
    shutil.copytree(ROOT / "src", target / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for module in sorted((source / "modules").glob("*.py")):
        shutil.copy2(module, target / "src/ergt/core" / module.name)
    subprocess.run(["git", "init", "-q", str(target)], check=True)   # keeps `git apply` inside the copy
    subprocess.run(["git", "apply", str(source / f"{name}.patch")], cwd=target, check=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=("lean_inference", "persistent_geometry"))
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    print(prepare(args.experiment, args.target))
