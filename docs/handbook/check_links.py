"""Check every address in this handbook. Standard library only.

    python docs/handbook/check_links.py
    python docs/handbook/check_links.py --evidence PATH    also check result links against a local clone of ERGT-R1

It checks that linked files exist, that `file:function` exists and contains the linked line, that every named test
exists, that numbered formulas and EQUATIONS.md list each other, and that math blocks are well formed.
"""
import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LINK = re.compile(r"\[([^\]\n]+)\]\(([^)\s]+)\)")
TEST = re.compile(r"`(?:python -m unittest tests\.test_handbook_formulas\.)?([A-Z]\w+\.test_\w+)`")
EVIDENCE = re.compile(r"https://github\.com/jalaljafari2009/ERGT-R1/blob/([0-9a-f]{40})/(.+)")


def definition(tree, dotted):
    node = tree
    for part in dotted.split("."):
        node = next((n for n in node.body if getattr(n, "name", None) == part), None)
        if node is None:
            return None
    return node


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", help="local clone (bare or not) of the evidence repository")
    args = parser.parse_args()
    problems, counts, trees = [], dict(code=0, files=0, evidence=0, tests=0, equations=0), {}

    def tree(path):
        if path not in trees:
            trees[path] = ast.parse(path.read_text(encoding="utf-8"))
        return trees[path]

    tests = tree(ROOT / "tests" / "test_handbook_formulas.py")
    tags, indexed = [], []
    for page in sorted(HERE.glob("*.md")):
        text = page.read_text(encoding="utf-8")
        bad = lambda message: problems.append(f"{page.name}: {message}")
        for label, target in LINK.findall(text):
            if target.startswith("http"):
                match = EVIDENCE.fullmatch(target)
                if not match:
                    bad(f"unexpected address {target}")
                    continue
                counts["evidence"] += 1
                if args.evidence and subprocess.run(["git", "-C", args.evidence, "cat-file", "-e",
                                                     f"{match[1]}:{match[2]}"], capture_output=True).returncode:
                    bad(f"no such record {match[2]}")
                continue
            name, _, anchor = target.partition("#")
            path = (HERE / name).resolve()
            counts["files"] += 1
            if not path.is_file():
                bad(f"no such file {name}")
                continue
            if path.suffix != ".py":
                continue
            counts["code"] += 1
            shown, _, function = label.partition(":")
            node = definition(tree(path), function) if function else None
            if node is None or not path.as_posix().endswith(shown):
                bad(f"{label} does not name a function in {name}")
            elif not re.fullmatch(r"L\d+", anchor) or not node.lineno <= int(anchor[1:]) <= node.end_lineno:
                bad(f"{label}: line {anchor} is outside {node.lineno}-{node.end_lineno}")
        for name in TEST.findall(text):
            counts["tests"] += 1
            if definition(tests, name) is None:
                bad(f"no test {name}")
        if page.name == "EQUATIONS.md":
            indexed = re.findall(r"^\| \[\((\d+\.\d+)\)\]", text, re.M)
        else:
            tags += re.findall(r"\\tag\{([^}]+)\}", text)
        if text.count("```") % 2:
            bad("unclosed code block")
        for block in re.findall(r"```math\n(.*?)```", text, re.S):
            if block.count("{") != block.count("}") or len(re.findall(r"\\left(?!arrow)", block)) != len(
                    re.findall(r"\\right(?!arrow)", block)):
                bad("unbalanced math: " + block[:50])
            if "\\operatorname" in block:
                bad("GitHub does not render \\operatorname")
        prose = re.sub(r"```.*?```|`[^`\n]*`", "", text, flags=re.S)
        for line in prose.splitlines():
            if line.count("$") % 2:
                bad("odd number of $: " + line[:60])
            if line.startswith("|") and any("|" in part for part in line.split("$")[1::2]):
                bad("bar inside table math: " + line[:60])
    counts["equations"] = len(tags)
    for tag in sorted(set(tags) ^ set(indexed)):
        problems.append(f"equation {tag} is missing in {'EQUATIONS.md' if tag in tags else 'the chapters'}")
    if len(set(tags)) != len(tags) or len(set(indexed)) != len(indexed):
        problems.append("an equation number is used twice")
    print(*problems, sep="\n")
    print(counts, "problems:", len(problems))
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
