"""Check every serialized story and negative controls against the ERGT parser."""
import copy
import hashlib
import json
import unittest
import ast
import logic
import language
from collections import Counter

import build as b
from ergt.nt3 import data, generator as g, kinship as k, wordvec


class Dataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pools = b.pools()
        cls.rows = {s:data.read_rows(s) for s in ("train","validation")}
        cls.rules = k.derive_type_rules(row["proof_state"] for row in cls.rows["train"])

    def test_manifest(self):
        for name, value in json.loads((b.HERE/"sha256.json").read_bytes()).items():
            self.assertEqual(hashlib.sha256((b.DEST.parent/name).read_bytes()).hexdigest(),value)
        data.download()
        words,vectors = wordvec.load("glove100_50k")
        self.assertEqual(len(words),50000)
        self.assertEqual(tuple(vectors.shape),(50000,100))

    def test_counts(self):
        stats = b.pattern_stats(self.rows["train"],self.pools)
        self.assertEqual(stats,json.loads((b.HERE/"patterns.json").read_bytes()))
        self.assertEqual(len(stats),30)
        self.assertTrue(all(item["train_distinct_observed"]>=60 for item in stats.values()))

    def test_pools(self):
        self.assertEqual(json.loads((b.DEST/"names.json").read_bytes()),b.NAMES)
        self.assertEqual(json.loads((b.DEST/"template_pools.json").read_bytes()),
                         dict(train=self.pools["train"],test=self.pools["test_b"],
                              test_a=self.pools["test_a"],test_b=self.pools["test_b"]))
        broken = copy.deepcopy(self.pools)
        key = "mother|female"
        broken["test_b"][key].popitem()
        broken["test_b"][key][next(iter(broken["train"][key]))] = 1
        with self.assertRaises(ValueError):
            b.validate_pools(broken)

    def test_every_story(self):
        self.assertEqual(self.rules,b.derive())
        self.assertEqual(len(self.rules),26)
        self.assertTrue(set(self.rules).isdisjoint(logic.REJECT))
        ids, stories = set(), set()
        for split,rows in self.rows.items():
            self.assertEqual(Counter(int(r["k"]) for r in rows),
                             {n:b.CFG[split]["per_length"] for n in (2,3,4)})
            for row in rows:
                self.assertNotIn(row["id"],ids)
                self.assertNotIn(row["story"],stories)
                ids.add(row["id"])
                stories.add(row["story"])
                b.validate(row,self.pools[split],self.rules)
                story = data.parse_row(row)
                known = {(a,w,z) for a,z,w in story.gold_edges()}
                for item in ast.literal_eval(row["proof_state"]):
                    self.assertEqual(len(item),1)
                    (head,body), = item.items()
                    self.assertTrue(set(body) <= known)
                    x,w,y = head
                    self.assertNotEqual(x,y)
                    self.assertEqual((body[0][0],body[0][2],body[1][2]),(x,body[1][0],y))
                    self.assertEqual(k.compose(body[0][1],body[1][1],self.rules),w)
                    known.add(head)
                self.assertEqual(head, (0,story.target,story.hops))

    def test_two_sided_counterexamples(self):
        people = logic.pedigree()
        father,mother,daughter,son = people[:4]
        self.assertEqual(daughter.parents,[father,mother])
        for person in [father,mother]:
            self.assertTrue(person.parents and all(p.parents for p in person.parents))
            for rel in ("sister","brother","aunt","uncle","grandmother","grandfather"):
                self.assertIn(rel,{g.relation(person,p) for p in people})
        for a,b in [(father,mother),(mother,father)]:
            aunt = next(p for p in people if g.relation(a,p)=="sister")
            uncle = next(p for p in people if g.relation(b,p)=="brother")
            for kid in (daughter,son):
                for start in (aunt,a.parents[0]):
                    for end in (uncle,b.parents[1]):
                        pair = tuple(k.LEXICON[g.relation(x,y)][0]
                                     for x,y in ((start,kid),(kid,end)))
                        self.assertIn(pair,logic.REJECT)
                        self.assertIsNone(g.relation(start,end))
                        self.assertIsNone(k.compose(g.relation(start,kid),g.relation(kid,end),self.rules))
        for depth in (3,4):
            seen = set()
            for pair,out,_ in logic.triples(logic.pedigree(depth)):
                if pair in self.rules:
                    self.assertEqual(self.rules[pair],out)
                    seen.add(pair)
            self.assertEqual(seen,set(self.rules))

    def test_direction_and_separation(self):
        names = b.NAMES["male"] + b.NAMES["female"]
        self.assertEqual(len(names),len(set(names)))
        self.assertGreaterEqual(min(map(len,b.NAMES.values())),100)
        masked = {}
        for split,pool in self.pools.items():
            masked[split] = set()
            for key,bucket in pool.items():
                w,sex = key.split("|")
                genders = {"Alex":sex,"Kim":k.LEXICON[w][1]}
                for frame in bucket:
                    text = frame.format(A="[Alex]",B="[Kim]")
                    self.assertEqual(language.read(text,genders)[:3],("Alex","Kim",w))
                    with self.assertRaises(ValueError):
                        language.read(text,dict(genders,Kim=g.OPPOSITE[genders["Kim"]]))
                    masked[split].update(data.story_templates(text))
        self.assertEqual(sum(map(len,masked.values())),len(set.union(*masked.values())))
        for text in ("[Alex] greeted her sister [Kim].","[Alex] has a aunt named [Kim].",
                     "[Alex] met [Kim].","[Alex] saw his sister [Kim] and his mother."):
            with self.assertRaises(ValueError):
                language.read(text,{"Alex":"male","Kim":"female"})

    def test_sampling_and_scoring(self):
        from report import counts
        self.assertEqual({row["k"] for row in self.rows["validation"][::15]}, {"2","3","4"})
        refs = [dict(id=str(i), k="4", answerable=str(int(i<2)),target_text="son") for i in range(6)]
        rows = [dict(id=str(i), hops="4", target="son", answerable=refs[i]["answerable"],
                     status=status, prediction=prediction)
                for i,(status,prediction) in enumerate([
                    ("answered","son"), ("answered","mother"), ("answered","son"),
                    ("no_path",""), ("tie","")])]
        self.assertEqual(counts(refs,rows)[4], {"right":1,"wrong":2,"abstain":2,"missing":1})
        with self.assertRaises(ValueError):
            counts(refs,rows+rows)

    def test_lock(self):
        from unittest.mock import patch
        import seed, panels
        with patch.object(seed.torch.cuda,"is_available",return_value=False):
            with self.assertRaises(ValueError):
                seed.verify_tiny()
        with patch.object(panels.protocol,"TINY",True):
            with self.assertRaises(ValueError):
                panels.ready()

    def test_corruptions(self):
        row = self.rows["train"][0]
        for key,value in (("k","6"),("proof_state","[]"),("edge_types","['wife','wife','wife']"),
                          ("story_edges","[(1,0),(1,2)]"),("target_text","unknown"),
                          ("genders",row["genders"].replace(":", "X:",1)),
                          ("story",row["story"].replace("[","[Unknown",1))):
            with self.subTest(key=key), self.assertRaises((ValueError,KeyError)):
                b.validate(dict(row,**{key:value}),self.pools["train"],self.rules)


if __name__ == "__main__":
    unittest.main()
