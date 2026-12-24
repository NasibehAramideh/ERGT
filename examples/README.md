# Examples

Three small A3 problems from this repository's generator, with four-step questions.

| Text | Reading by ERGT, seed 21101 | Answer |
| --- | --- | --- |
| `a3/base.txt` | `a3/reading_base.json` | `candidate_b` |
| `a3/edited.txt`, the base with one relation changed | `a3/reading_edited.json` | `candidate_a` |
| `a3/unsupported.txt` | `a3/reading_unsupported.json` | `abstain` |

`a3/expected.json` holds the answers computed from the text alone, and says which fact was edited.

```bash
python -m ergt replay examples/a3/reading_edited.json
```
