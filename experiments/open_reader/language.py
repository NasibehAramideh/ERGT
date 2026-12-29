"""Recognize the endpoints of exactly one kinship phrase, in either name order."""
import json
import re
from pathlib import Path

from ergt.nt3 import generator as g, kinship as k, templates as t

FRAMES = json.loads(Path(__file__).with_name("frames.json").read_bytes())
# These recognizers see rendered text only. They never consult the template key.
A = r"\[(?P<a>[A-Za-z]+)\]"
B = r"\[(?P<b>[A-Za-z]+)\]"
R = r"(?P<word>" + "|".join(g.STATED) + r")\b"
P = r"(?P<p>his|her)"
GRAMMAR = {
    "pronoun": A+r"[^\[\]]*?\b"+P+" "+R+" "+B,
    "possessive": A+"'s "+R+", "+B,
    "named": A+r" has (?P<article>an?) "+R+" (?:called|named) "+B,
    "copula": B+r"[^\[\]]*?\bis the "+R+" of "+A,
    "apposition": "^"+B+", "+A+"'s "+R+",",
    "delayed": A+r"[^\[\]]*?\b"+P+" "+R+r", [\w ]+ (?:called|named) "+B,
    "relative_first": "^The "+R+" of "+A+", "+B+",",
    "relation_last": A+r" [\w ]+ "+B+" as "+P+" "+R,
}
MATCHERS = {key:re.compile(pattern) for key,pattern in GRAMMAR.items()}
KIN = re.compile(r"\b(?:"+"|".join(k.WORDS)+r")\b", re.I)
PRONOUN = {"female":"her","male":"his"}
SIZES = {"train":68,"validation":12,"test_a":12,"test_b":12}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def article(word):
    return "an" if word[0] in "aeiou" else "a"


def read(text, genders):
    hits = [(s,m.groupdict()) for s,pattern in MATCHERS.items() if (m:=pattern.search(text))]
    require(len(hits)==1 and len(KIN.findall(text))==1 and text.count("[")==2, text)
    shape, fields = hits[0]
    a,b,w = (fields[x] for x in ("a","b","word"))
    require(a!=b and k.LEXICON[w][1]==genders[b], text)
    require(fields.get("p",PRONOUN[genders[a]])==PRONOUN[genders[a]], text)
    require(fields.get("article",article(w))==article(w), text)
    if w in ("wife","husband"):
        require(genders[a]!=genders[b], text)
    return a,b,w,shape


def pools():
    result = {}
    require(set(FRAMES)==set(SIZES), "split names")
    shapes = set(FRAMES["train"])
    require(len(shapes)>=5 and shapes==set(FRAMES["test_a"])==set(FRAMES["validation"]), "shapes")
    require(len(FRAMES["test_b"])>=2 and shapes.isdisjoint(FRAMES["test_b"]), "B leakage")
    for split, groups in FRAMES.items():
        result[split] = {}
        for word in g.STATED:
            for gender,p in PRONOUN.items():
                target = k.LEXICON[word][1]
                if k.LEXICON[word]==("SO",gender):
                    continue
                bucket = result[split][word+"|"+gender] = {}
                for shape, texts in groups.items():
                    require(texts, shape)
                    for text in texts:
                        frame = text.format(A="{A}",B="{B}",r=word,p=p,art=article(word))
                        rendered = frame.format(A="[Source]",B="[Target]")
                        require(read(rendered,{"Source":gender,"Target":target}) ==
                                ("Source","Target",word,shape),frame)
                        if shape in ("pronoun","possessive"):
                            require(t._checked(frame,word),frame)
                        bucket[frame] = 1
    validate_pools(result)
    return result


def validate_pools(result):
    used = {}
    for split,n in SIZES.items():
        require(len(result[split])==30, split)
        for key,bucket in result[split].items():
            require(len(bucket)==n, key)
            for frame in bucket:
                masked = re.sub(r"\{[AB]\}", "X", frame).lower()
                require(used.setdefault(masked,split)==split, "cross-split collision")
                require(len(t.SENTENCE_SPLIT.split(frame))==1, frame)
