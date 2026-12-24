"""Command line.

    python -m ergt read   --checkpoint CKPT --text-file problem.txt [--out reading.json]
    python -m ergt replay reading.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="ergt", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    read = commands.add_parser("read", help="read one A3 problem with a trained model")
    read.add_argument("--checkpoint", type=Path, required=True)
    read.add_argument("--text-file", type=Path, required=True)
    read.add_argument("--out", type=Path)
    read.add_argument("--threads", type=int, default=2)
    again = commands.add_parser("replay", help="recompute the decision of a saved reading; needs no model")
    again.add_argument("reading", type=Path)
    args = parser.parse_args(argv)
    if args.command == "replay":
        from .a3.replay import replay
        record = json.loads(args.reading.read_text(encoding="utf-8"))
        result = replay(record)
        result["matches_saved_decision"] = all(result[key] == record["decision"][key] for key in ("answer", "candidate_costs"))
        print(json.dumps(result, indent=2))
        return 0 if result["matches_saved_decision"] else 1
    import torch
    from .a3.reader import A3Reader
    torch.set_num_threads(args.threads)
    text = json.dumps(A3Reader.from_checkpoint(args.checkpoint).read(args.text_file.read_text(encoding="utf-8")).to_dict(), indent=2)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
