"""Quick checks without weights. Run: python -m unittest discover -s tests"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
A3 = ROOT / "examples" / "a3"


class Decision(unittest.TestCase):
    def test_saved_readings_replay(self):
        from ergt.a3.replay import replay
        expected = json.loads((A3 / "expected.json").read_text(encoding="utf-8"))["answers"]
        for name, answer in expected.items():
            reading = json.loads((A3 / f"reading_{name}.json").read_text(encoding="utf-8"))
            self.assertEqual(replay(reading)["answer"], answer)
            self.assertEqual(replay(reading)["candidate_costs"], reading["decision"]["candidate_costs"])

    def test_labels_follow_the_text(self):
        from ergt.a3.prototype_benchmark import parse_raw, solve
        expected = json.loads((A3 / "expected.json").read_text(encoding="utf-8"))["answers"]
        names = ("candidate_a", "candidate_b", "abstain")
        for name, answer in expected.items():
            self.assertEqual(names[solve(*parse_raw((A3 / f"{name}.txt").read_text(encoding="utf-8")))], answer)


class Model(unittest.TestCase):
    def test_transport_variants_share_the_substrate(self):
        from ergt.nt3.runtime import self_test
        self.assertEqual(self_test()["geometry_equivalence_max_abs_difference"], 0.0)

    def test_foreign_text_is_refused(self):
        from ergt.a3.reader import UnsupportedInputError, check_format
        with self.assertRaises(UnsupportedInputError):
            check_format("def f ( x ) : return x".split(), 768)


if __name__ == "__main__":
    unittest.main()
