"""Deterministic standalone T42 data builder. No external language input."""
import ast
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from ergt.nt3 import data, generator as g, kinship as k, templates as t

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_bytes())
NAMES = json.loads((HERE / "names.json").read_bytes())
DEST = g.NT3_DATA
# Only consequences of the nuclear-family constraints. See README for proof.
# Omit other candidates even when a sample happens to support them.
SAFE = {
    "SO": {"child":"child", "grand":"grand", "inv-child":"inv-in-law",
           "inv-in-law":"inv-child", "in-law":"in-law"},
    "child": {"SO":"in-law", "child":"grand", "inv-child":"SO",
              "sibling":"child", "un":"grand"},
    "inv-child": {"SO":"inv-child", "child":"sibling", "inv-child":"inv-grand",
                  "sibling":"inv-un", "inv-in-law":"inv-grand"},
    "sibling": {"sibling":"sibling", "inv-child":"inv-child", "child":"un",
                "inv-grand":"inv-grand", "inv-un":"inv-un"},
    "grand": {"sibling":"grand", "inv-un":"child"},
    "inv-grand": {"SO":"inv-grand"},
    "in-law": {"SO":"child", "child":"grand", "inv-in-law":"SO"},
    "inv-in-law": {"SO":"inv-in-law"},
    "un": {"sibling":"un", "inv-un":"sibling"},
    "inv-un": {"inv-child":"inv-grand"}
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def derive():
    rng = random.Random(CFG["family_seed"])
    observed = defaultdict(set)
    for _ in range(12):
        people = g.build_family(rng)
        edges = {(a,b): k.LEXICON[w][0] for a in people for b in people
                 if (w := g.relation(a,b))}
        for (a,b), x in edges.items():
            for c in people:
                if a != c and (b,c) in edges:
                    observed[x, edges[b,c]].add(edges.get((a,c)))  # retain None
    rules = {}
    for x, options in SAFE.items():
        for y, z in options.items():
            check(observed[x,y] == {z}, (x,y,observed[x,y]))
            rules[x,y] = next(iter(observed[x,y]))
    return rules


def pools():
    result = {}
    frames = json.loads((HERE / "frames.json").read_bytes())
    for split, texts in frames.items():
        result[split] = {}
        for w in g.STATED:
            for gender, p in (("male","his"), ("female","her")):
                if k.LEXICON[w] == ("SO",gender):
                    continue
                result[split][w+"|"+gender] = {
                    s.format(A="{A}", B="{B}", p=p, r=w): 1 for s in texts}
    validate_pools(result)
    return result


def validate_pools(result):
    all_names = NAMES["male"] + NAMES["female"]
    check(len(set(all_names)) == len(all_names) and min(map(len,NAMES.values())) >= 24,
          "duplicate or insufficient names")
    used = set()
    for split, count in (("train",20), ("validation",8), ("test",8)):
        check(len(result[split]) == 30, "missing keys")
        for key, texts in result[split].items():
            word, gender = key.split("|")
            check(len(texts) == count, key)
            for s in texts:
                masked = s.lower().replace("{a}", "x").replace("{b}", "x")
                check(masked not in used and s.count("{A}") == s.count("{B}") == 1, s)
                used.add(masked)
                check(t._checked(s,word) and re.findall(r"\b(his|her)\b",s) ==
                      ["his" if gender=="male" else "her"], s)
                check(len(t.SENTENCE_SPLIT.split(s)) == 1, s)


def proof(words, rules):
    # Contiguous chart, deterministic first valid binary decomposition.
    chart = {(i,i+1):(w,[]) for i,w in enumerate(words)}
    for size in range(2,len(words)+1):
        for i in range(len(words)-size+1):
            j = i+size
            for b in range(i+1,j):
                if (i,b) not in chart or (b,j) not in chart:
                    continue
                x,l = chart[i,b]
                y,r = chart[b,j]
                z = k.compose(x,y,rules)
                if z:
                    chart[i,j] = z, l+r+[{(i,z,j):[(i,x,b),(b,y,j)]}]
                    break
    return chart.get((0,len(words)),(None,[]))


class Witness(g.Generator):
    def chain(self, *args, **kw):
        self.last = super().chain(*args, **kw)
        return self.last


def validate(row, pool, rules):
    parsed = data.parse_row(row)
    n = parsed.hops
    names = parsed.names
    check(n in (2,3,4) and n == int(row["sentences"]) == len(parsed.templates)
          and parsed.query == (0,n) and parsed.answerable and parsed.kind == "plain", row["id"])
    check(len(set(names)) == len(names) == n+1 and
          all(s in NAMES[gender] for s,gender in zip(names,parsed.genders)), "names")
    words = ast.literal_eval(row["edge_types"])
    check(len(words)==n and ast.literal_eval(row["story_edges"]) ==
          [(i,i+1) for i in range(n)], "chain")
    for i, sentence in enumerate(t.SENTENCE_SPLIT.split(row["story"])):
        found = re.findall(r"\[([^\]]+)\]",sentence)
        check(len(found)==2 and set(found)==set(names[i:i+2]), "wrong entities")
        stated = t.stated_by_text(sentence, list(names), list(parsed.genders))
        check(stated.get((i,i+1))==words[i], "contradiction")
        a,b = map(names.index,found)
        frame = sentence.replace("["+names[a]+"]","{A}").replace("["+names[b]+"]","{B}")
        check(frame in pool[stated[a,b]+"|"+parsed.genders[a]], "template outside split")
    result, steps = proof(words,rules)
    check(result == parsed.target and len(steps)==n-1 and
          ast.literal_eval(row["proof_state"]) == steps, "proof mismatch")
    check(t.solve_target(row,rules)["answer"] == result, "solver mismatch")


def generate(split, pool, rules):
    spec = CFG[split]
    engine = Witness(pool, NAMES, rules, random.Random(spec["seed"]))
    rows, seen = [], set()
    for index in range(spec["per_length"]):
        for n in CFG["lengths"]:
            for _ in range(150):
                row = engine.story(n,split,index)
                if not row or row["story"] in seen:
                    continue
                people,path,words,target = engine.last
                result,steps = proof(words,rules)
                if result != target:
                    continue
                for step in steps:
                    for (a,w,b),body in step.items():
                        for i,label,j in [(a,w,b),*body]:
                            check(g.relation(people[path[i]],people[path[j]])==label,"tree mismatch")
                row["proof_state"] = repr(steps)
                validate(row,pool,rules)
                rows.append(row)
                seen.add(row["story"])
                break
            else:
                raise RuntimeError((split,n,index))
        if index%100==0:
            print(split,len(rows),flush=True)
    return rows


def write(path, value):
    path.write_bytes((json.dumps(value,indent=2,sort_keys=True)+"\n").encode())


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    check(not any(DEST.iterdir()), "Use a fresh ERGT_HOME")
    pool = pools()
    rules = derive()
    train = generate("train", pool["train"], rules)
    actual = k.derive_type_rules(r["proof_state"] for r in train)
    check(actual.items() <= rules.items(),"unverified rule")
    validation = generate("validation", pool["validation"], actual)
    # The unchanged Tiny evaluation takes every 15th row. Group by length
    # so its stride covers all three lengths instead of aliasing the cycle.
    validation.sort(key=lambda row: int(row["k"]))
    for split,rows in [("train",train),("validation",validation)]:
        t.write_csv(DEST/(split+".csv"), rows)
    write(DEST/"template_pools.json",{key:pool[key] for key in ("train","test")})
    write(DEST/"names.json",NAMES)
    print("Learned rules",len(actual), "of",len(rules), sorted(set(rules)-set(actual)))
    for path in sorted(DEST.iterdir()):
        print(hashlib.sha256(path.read_bytes()).hexdigest(),path.name)


if __name__ == "__main__":
    main()
