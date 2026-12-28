# Contributing

A failed reproduction, a counterexample or a test that breaks a claim is as welcome as new code.

1. Open an issue that states the question, the expected result and what would prove it wrong.
2. Work on a branch and open a pull request. The maintainer merges.
3. Run `python -m unittest discover -s tests`. It needs no weights.
4. A faster path must return the same values as the reference. Show it with `tests/check_variants.py` and keep it opt-in.
5. Report wrong answers and abstentions separately, name the seeds, and include runs that failed.

## What must stay out

- CLUTRR stories, NT3 training data, templates and NT3 checkpoints (CC BY-NC 4.0, see [THIRD_PARTY.md](THIRD_PARTY.md)).
- Personal data, credentials and local paths.
- Text or figures of articles that are under review.

## Do not rewrite history

Commit `09379dc` is pinned by stored experiment records. Published commits are never squashed, rebased or force-pushed.

By contributing you agree that your contribution is published under the license of this repository.
