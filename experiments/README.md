# Experiments

Variants that are not part of the reference model. Nothing in `src/ergt` imports them.

| Folder | What it changes | Status |
| --- | --- | --- |
| `lean_inference/` | Computes pair distances in blocks and returns only the 14 fields the decision needs. Includes an optional cache between requests | The 14 fields are equal to the reference on the checked problems |
| `persistent_geometry/` | Reads a problem in regions, joins them by shared entities, and updates only the regions that an edit touches | Pilot, checked on a few A3 problems only |
| `world_designs/` | Replaces the eight connection laws by one or two learned ones, or by token distance | Not equivalent to the reference |

## Run one

The first two are patches on the core. This makes a patched copy in a new folder and leaves the sources alone:

```bash
python experiments/prepare.py lean_inference /tmp/ergt_lean
PYTHONPATH=/tmp/ergt_lean/src python your_script.py
```

Lean inference is used inside a session:

```python
import torch
from ergt.a3.reader import A3Reader
from ergt.core.focus_runtime import Session

reader = A3Reader.from_checkpoint("checkpoint.pt")
session = Session("lean", reader.model, "my-project")   # or "reuse"
with torch.inference_mode(), session.request():
    outputs = reader.forward(text)                       # reduced output, CPU only
```

`tests/check_variants.py` shows how to call the regional reader. `world_designs.py` is an ordinary module: put its folder on `PYTHONPATH` and call `build_world_model(config, name)`. Its models have to be trained before use.
