"""Compare the optimized and experimental variants with the reference on one checkpoint.

    python tests/check_variants.py --checkpoint CHECKPOINT [--part frontier|lean|persistent]

Problems come from the A3 generator with a seed that no study split uses. Nothing is
timed here: this checks equality only.
"""
import argparse
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def problems(groups):
    from ergt.a3.prototype_benchmark import make_a3_group
    rng, rows = random.Random(20261225), []
    for family, hops, scenario in groups:
        rows += [r["raw_text"] for r in make_a3_group(rng, hops, scenario, family, f"check:{len(rows)}") if not r["bypass"]]
    return rows


SHORT = [(f, h, s) for f in ("two_corridors", "branching_dag_ood") for h in (4, 8)
         for s in ("typed", "action", "payload", "deficit")]
LONG = [("two_corridors", 16, "typed"), ("two_corridors", 32, "action")]


def tensors_equal(a, b, keys):
    import torch
    for key in keys:
        x, y = a[key], b[key]
        if not torch.is_tensor(x):
            if x != y:
                return False
        elif x.dtype != y.dtype or x.shape != y.shape or x.numpy().tobytes() != y.numpy().tobytes():
            return False
    return True


def frontier(checkpoint):
    from ergt.a3.reader import A3Reader
    from ergt.optimized import frontier_closure
    reader, bad = A3Reader.from_checkpoint(checkpoint), 0
    texts = problems(SHORT) + problems(LONG)
    for text in texts:
        reference = reader.forward(text)
        with frontier_closure():
            candidate = reader.forward(text)
        tokens = text.split()
        same = (reference.keys() == candidate.keys() and tensors_equal(reference, candidate, reference)
                and reader.describe(tokens, reference).to_dict() == reader.describe(tokens, candidate).to_dict())
        bad += not same
    return {"part": "frontier", "problems": len(texts), "output_fields": len(reference), "different": bad}


def lean(checkpoint):
    import torch
    from ergt.a3.a3_decision_rules import decide_both
    from ergt.a3.reader import A3Reader
    from ergt.core.focus_runtime import Session
    from ergt.core.native_solver import LEAN_DECISION_FIELDS
    reader, bad = A3Reader.from_checkpoint(checkpoint), {"lean": 0, "reuse": 0}
    decisions = dict(bad)
    texts = problems(SHORT) + problems(LONG[:1])
    sessions = {mode: Session(mode, reader.model, "check") for mode in bad}
    for text in texts:
        reference = reader.forward(text)
        for mode, session in sessions.items():
            with torch.inference_mode(), session.request():
                candidate = reader.forward(text)
            # Lean mode returns the decision fields and an echo of the input ids, nothing else.
            bad[mode] += not (set(candidate) == {*LEAN_DECISION_FIELDS, "raw_token_ids"}
                              and tensors_equal(reference, candidate, LEAN_DECISION_FIELDS))
            # The decision is recomputed from the reduced output with the reference rule.
            a, b = decide_both(reference, reader.model.config), decide_reduced(candidate, reader.model.config)
            decisions[mode] += (a.path_consistent[0], tuple(a.path_candidate_valid_action[0])) != b
    return {"part": "lean", "problems": len(texts), "output_fields": len(LEAN_DECISION_FIELDS), "different": bad,
            "different_decisions": decisions}


def decide_reduced(out, config):
    from ergt.a3.a3_decision_rules import predicted_graph
    from ergt.a3.constrained_replica import constrained_replica
    r = constrained_replica(*predicted_graph(out, config, 0), terminal_mass_floor=config.terminal_mass_floor,
                            boundary_deficit_ceiling=config.boundary_deficit_ceiling,
                            action_margin=config.action_margin, max_hops=config.max_hops)
    return r["answer"], tuple(r["candidate_valid_action"])


def persistent(checkpoint):
    import torch
    from ergt.a3.reader import A3Reader
    from ergt.core.persistent_pilot import Pilot
    from ergt.core.persistent_support import Engine
    torch.set_num_threads(1)
    engine = Engine(A3Reader.from_checkpoint(checkpoint))
    examples = ROOT / "examples" / "a3"
    base, edited = (engine.encode((examples / f"{n}.txt").read_text(encoding="utf-8")) for n in ("base", "edited"))
    with tempfile.TemporaryDirectory() as scratch, torch.inference_mode():
        pilot, result = Pilot(engine, scratch), {"part": "persistent"}
        for name, x in (("base", base), ("edited", edited)):
            whole = engine.joined(*engine.decode(engine.model(**x)))
            split = pilot.partition(x, False)
            result[name] = {"windows": split["windows"], "same_graph": split["out"]["graph_sha256"] == whole["graph_sha256"],
                            "same_costs": split["out"]["costs"] == whole["costs"], "answer": split["out"]["decision"]}
        state = pilot.build(base, [])
        first = pilot.inspect(state)
        pilot.replace(state, edited)
        second = pilot.inspect(state)
        rebuilt = pilot.inspect(pilot.build(edited, []))
        pilot.replace(state, base)
        third = pilot.inspect(state)
    result["update_equals_rebuild"] = second == rebuilt
    result["withdrawal_restores"] = third == first
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--part", choices=("frontier", "lean", "persistent"))
    parser.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inner:
        result = globals()[args.part](args.checkpoint)
        print(json.dumps(result))
        counts = json.dumps([result.get("different", 0), result.get("different_decisions", 0)])
        return int("false" in json.dumps(result) or any(digit in counts for digit in "123456789"))
    sys.path.insert(0, str(ROOT / "experiments"))
    from prepare import prepare
    import os
    failed = 0
    for part in (args.part,) if args.part else ("frontier", "lean", "persistent"):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            source = ROOT / "src"
            if part != "frontier":
                source = prepare({"lean": "lean_inference", "persistent": "persistent_geometry"}[part], Path(folder) / "build") / "src"
            env = dict(os.environ, PYTHONPATH=str(source), PYTHONDONTWRITEBYTECODE="1")
            failed += subprocess.run([sys.executable, str(Path(__file__).resolve()), "--inner", "--part", part,
                                      "--checkpoint", args.checkpoint], env=env).returncode != 0
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
