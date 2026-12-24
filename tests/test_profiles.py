"""Profile checks without weights: an A3 model with random parameters runs the real code path."""
import hashlib
import json
import logging
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ergt import profiles  # noqa: E402

A3_TEXT = (ROOT / "examples/a3/base.txt").read_text(encoding="utf-8").strip()
ADDED = {"src/ergt/optimized/__init__.py", "src/ergt/optimized/frontier.py", "src/ergt/profiles.py"}


def a3_reader():
    import torch
    from ergt.a3.a3_train import make_config
    from ergt.a3.kernels import build_model
    from ergt.a3.reader import HASH_BUCKETS, A3Reader
    from ergt.core.data_schema import PAD_TOKEN, UNK_TOKEN, TrainOnlyTokenizer
    words = [PAD_TOKEN, UNK_TOKEN, *sorted(set(A3_TEXT.split()))]
    tokenizer = TrainOnlyTokenizer(token_to_id={w: i for i, w in enumerate(words)}, hash_bucket_count=HASH_BUCKETS)
    torch.manual_seed(5)
    model = build_model(make_config(tokenizer), "kernel_identity").eval().requires_grad_(False)
    return A3Reader(model, tokenizer, "kernel_identity", 0, "none")


class StoryReader:
    def read(self, text, genders, query):
        if not genders:
            raise ValueError("no persons")
        return {"answer": text}


class CoreIsUnchanged(unittest.TestCase):
    def test_every_reference_file_has_the_blob_of_2a1b6fc(self):
        listed = [line.split(" ", 1) for line in
                  (ROOT / "tests/reference_2a1b6fc.txt").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(listed), 55)
        for blob, name in listed:
            data = (ROOT / name).read_bytes()
            self.assertEqual(hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(), blob, name)
        present = {p.relative_to(ROOT).as_posix() for p in (ROOT / "src").rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts and ".egg-info" not in str(p)}
        self.assertEqual(present - {name for _, name in listed}, ADDED)


class Routing(unittest.TestCase):
    def check(self, profile, **expected):
        self.assertEqual(tuple(profile), profiles.PROFILE_KEYS)
        json.dumps(profile, allow_nan=False)
        self.assertEqual({k: profile[k] for k in expected}, expected)

    def test_nt3_reports_the_reference(self):
        args = ("story", {"Ava": "female"}, ("Ava", "Ben"))
        for name in ("OPTIMIZED", "DIAGNOSTIC"):
            record, profile = profiles.read(StoryReader(), profiles.NT3_TASK, args, name)
            self.assertEqual(record, {"answer": "story"})
            self.check(profile, requested=name, used="REFERENCE", reason="no_closure_on_nt3_path", fallback=False,
                       error_type=None, closure_calls=0, closure_function=None, steps_executed=None)

    def test_profiles_that_are_not_built_say_so(self):
        for name in ("INCREMENTAL", "EXPERIMENTAL"):
            for task in profiles.TASKS:
                self.assertEqual(profiles.resolve(task, name), ("REFERENCE", "not_in_this_build"))
            _, profile = profiles.read(StoryReader(), profiles.NT3_TASK, ("s", {"a": "male"}, ()), name)
            self.check(profile, requested=name, used="REFERENCE", reason="not_in_this_build", fallback=True)

    def test_unknown_names_are_refused(self):
        for task, name in ((profiles.A3_TASK, "FAST"), (profiles.A3_TASK, "optimized"),
                           (profiles.A3_TASK, None), ("code", "REFERENCE")):
            with self.assertRaises(ValueError):
                profiles.resolve(task, name)


class A3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = a3_reader()
        cls.reference, cls.profile = profiles.read(cls.reader, profiles.A3_TASK, (A3_TEXT,))

    check = Routing.check

    def read(self, name, text=A3_TEXT):
        return profiles.read(self.reader, profiles.A3_TASK, (text,), name)

    def tearDown(self):
        profiles._require_reference()       # no test may leave the swap in place

    def test_reference(self):
        self.assertEqual(self.reference, self.reader.read(A3_TEXT).to_dict())
        self.check(self.profile, requested="REFERENCE", used="REFERENCE", reason="requested", fallback=False,
                   error_type=None, closure_calls=0, closure_function=None, steps_executed=None)

    def test_optimized_is_observed(self):
        record, profile = self.read("OPTIMIZED")
        self.assertEqual(json.dumps(record), json.dumps(self.reference))
        self.check(profile, used="OPTIMIZED", reason="requested", fallback=False, error_type=None, closure_calls=1,
                   closure_function="ergt.optimized.frontier.frontier_geodesic_closure")
        self.assertGreater(profile["steps_executed"], 0)

    def test_diagnostic_agrees(self):
        record, profile = self.read("DIAGNOSTIC")
        self.assertEqual(record, self.reference)
        self.check(profile, used="DIAGNOSTIC", reason="outputs_equal", fallback=False, closure_calls=1)

    def fails(self, name, closure, error_type, reason="optimized_path_failed", level=logging.WARNING):
        with mock.patch("ergt.optimized.frontier.frontier_geodesic_closure", closure), \
                self.assertLogs("ergt.profiles", level):
            record, profile = self.read(name)
        self.assertEqual(json.dumps(record), json.dumps(self.reference))
        self.check(profile, requested=name, used="REFERENCE", reason=reason, fallback=True, error_type=error_type)
        return profile

    def test_injected_exception_returns_the_reference(self):
        def broken(**inputs):
            raise ArithmeticError("injected")
        for name in ("OPTIMIZED", "DIAGNOSTIC"):
            self.assertEqual(self.fails(name, broken, "ArithmeticError")["closure_calls"], 1)

    def altered(self, change):
        from ergt.optimized.frontier import frontier_geodesic_closure

        def closure(**inputs):
            result = frontier_geodesic_closure(**inputs)
            return replace(result, hard_action=change(result.hard_action))
        return closure

    def test_non_finite_cost_returns_the_reference(self):
        for value in (float("nan"), float("inf")):
            closure = self.altered(lambda cost: cost.clone().fill_(value))
            for name in ("OPTIMIZED", "DIAGNOSTIC"):
                self.fails(name, closure, "NonFiniteResult")

    def test_diagnostic_mismatch_is_loud(self):
        self.fails("DIAGNOSTIC", self.altered(lambda cost: cost + 1.0), "DiagnosticMismatch",
                   "diagnostic_mismatch", logging.ERROR)

    def test_a_swap_that_never_ran_is_not_called_optimized(self):
        class Bypass:
            read = staticmethod(lambda text: {"answer": "abstain"})
        with self.assertLogs("ergt.profiles", logging.WARNING):
            _, profile = profiles.read(Bypass, profiles.A3_TASK, (A3_TEXT,), "OPTIMIZED")
        self.check(profile, used="REFERENCE", fallback=True, error_type="ClosureNotObserved", closure_calls=0)

    def test_reference_is_not_claimed_under_a_foreign_swap(self):
        from ergt.optimized import frontier_closure
        with frontier_closure(), self.assertRaises(profiles.ReferenceNotInstalled):
            self.read("REFERENCE")

    def test_bad_input_fails_as_in_the_reference(self):
        for text in ("def f ( x ) : return x", "", "nodes a ; facts a b query", " ".join(["nodes"] * 769), None):
            with self.assertRaises(Exception) as plain:
                self.reader.read(text)
            for name in profiles.PROFILES:
                with self.assertRaises(type(plain.exception)) as caught:
                    self.read(name, text)
                self.assertIs(type(caught.exception), type(plain.exception))
                self.assertEqual(str(caught.exception), str(plain.exception))
                self.assertIsNone(caught.exception.__context__)

    def test_comparison_sees_bits_types_and_keys(self):
        import torch
        zero = torch.zeros(2)
        self.assertEqual(profiles.compare_outputs({"a": zero}, {"a": zero.clone()}), [])
        for other in ({"a": -zero}, {"a": zero.double()}, {"a": zero[None]}, {}, {"a": zero, "b": zero}):
            self.assertTrue(profiles.compare_outputs({"a": zero}, other))


if __name__ == "__main__":
    unittest.main()
