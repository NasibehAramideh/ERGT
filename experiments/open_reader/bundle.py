"""Build a matched notebook and input archive with no account or network requirement for ERGT."""
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = json.loads((HERE/"config.json").read_bytes())
MANIFEST = json.loads((HERE/"sha256.json").read_bytes())
EXPERIMENT = ("build.py","test_open.py","tiny.py","stage.py","report.py","vec.py","gpu_colab.py",
              "bundle.py","config.json","sha256.json","names.json","frames.json","README.md","LICENSE")


def pack(folder):
    home = Path(os.environ["ERGT_HOME"]).resolve()
    folder.mkdir(parents=True,exist_ok=True)
    archive = folder/"T42_inputs.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        def put(key, content):
            z.writestr(zipfile.ZipInfo(key, (2026,12,29,0,0,0)),content,zipfile.ZIP_DEFLATED)
        # Obtain unchanged code and test fixtures directly from the fixed Git object.
        import io
        tree = subprocess.check_output(["git","archive","--format=zip",CONFIG["upstream"],
            "src","tests","examples","experiments/persistent_geometry/modules","LICENSE","README.md","THIRD_PARTY.md","pyproject.toml",
            "docs/REPRODUCE.md","docs/DATA_AND_MODELS.md","CONTRIBUTING.md"],cwd=ROOT)
        with zipfile.ZipFile(io.BytesIO(tree)) as upstream:
            for name in sorted(upstream.namelist()):
                if not name.endswith("/"):
                    put("ERGT/"+name,upstream.read(name))
        for name in EXPERIMENT:
            put("ERGT/experiments/open_reader/"+name,(HERE/name).read_bytes())
        for name,digest in MANIFEST.items():
            content = (home/"nt3/data"/name).read_bytes()
            if hashlib.sha256(content).hexdigest()!=digest:
                raise ValueError(name)
            put("home/nt3/data/"+name,content)
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    code = (HERE/"gpu_colab.py").read_text(encoding="utf-8").replace("__INPUT_HASH__",checksum)
    compile(code,"colab","exec")
    intro = """# T42 • Open Reader | GPU smoke test
**Seed 21101 · 20 steps · no full training**

1. Select **Runtime → Change runtime type → GPU**.
2. Run the cell and select **T42_inputs.zip** from the same package.
3. Keep the downloaded report ZIP. If blocked, download the printed path via Files.

This uses temporary storage. No Drive mount, GitHub token, checkpoint upload or final panels.
The ZIP contains original stories, ERGT code and a verified GloVe subset. See the enclosed license notes.
"""
    nb = {"nbformat":4,"nbformat_minor":5,
          "metadata":{"accelerator":"GPU","kernelspec":{"name":"python3","display_name":"Python 3"},
                      "colab":{"name":"T42_Tiny.ipynb"}},
          "cells":[{"id":"guide","cell_type":"markdown","metadata":{},"source":intro.splitlines(True)},
                   {"id":"run-tiny","cell_type":"code","metadata":{},"source":code.splitlines(True),
                    "outputs":[],"execution_count":None}]}
    (folder/"T42_Tiny.ipynb").write_text(json.dumps(nb,indent=1),encoding="utf-8")
    print(archive,checksum)


if __name__=="__main__":
    pack(Path(sys.argv[1]).resolve())
