"""Check every serialized story and negative controls against the ERGT parser."""
import copy
import hashlib
import json
import unittest
from collections import Counter

import build as b
from ergt.nt3 import data, kinship as k, templates as t, wordvec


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

    def test_pools(self):
        self.assertEqual(json.loads((b.DEST/"names.json").read_bytes()),b.NAMES)
        self.assertEqual(json.loads((b.DEST/"template_pools.json").read_bytes()),
                         {key:self.pools[key] for key in ("train","test")})
        broken = copy.deepcopy(self.pools)
        key = "mother|female"
        broken["test"][key].popitem()
        broken["test"][key][next(iter(broken["train"][key]))] = 1
        with self.assertRaises(ValueError):
            b.validate_pools(broken)

    def test_every_story(self):
        self.assertTrue(self.rules.items() <= b.derive().items())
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
                self.assertEqual(t.correct_row(row)[1],{"agree":int(row["k"])})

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
