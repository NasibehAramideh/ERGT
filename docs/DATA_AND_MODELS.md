# Data, weights and their terms

The repository holds code, settings and small A3 examples. Everything else is a local input under `ERGT_HOME` (default `./ergt_home`, ignored by Git).

```text
$ERGT_HOME/
  a3/a3_seeds/seed_<seed>/<split>.jsonl          made by ergt.a3.a3_dataset
  a3/a3_fresh/                                   made by ergt.a3.fresh_splits
  nt3/data/gen_train234_test2to10/*.csv          CLUTRR files that you supply
  nt3/data/gen_train23_test2to10/test.csv        CLUTRR file that you supply
  nt3/data/nt3/                                  made by ergt.nt3.build_data
  nt3/data/word_vectors/glove.6B.100d.top50k.pt  vector subset that you supply
```

| Asset | Included | How to get it |
| --- | --- | --- |
| A3 data | No | Generate it. It is deterministic for a seed |
| A3 weights | No | Train them, or ask the project owner for a local copy |
| NT3 data and templates | No | Build from CLUTRR (CC BY-NC 4.0) |
| NT3 weights | No | Train them, or ask the project owner. They are derived from CLUTRR |
| Word vectors | No | First 50,000 lines of `glove.6B.100d.txt`, saved with `torch.save({"words": [...], "vectors": tensor}, path)`. The loader checks the file's SHA-256, so a file you save yourself needs its own entry in `nt3/wordvec.py` |

A checkpoint already contains the vocabulary it was trained with. An A3 reader needs only the checkpoint. An NT3 reader needs the checkpoint and the word vectors.

Checkpoints are loaded with `weights_only=True`, which refuses arbitrary Python objects. Compare a checkpoint's SHA-256 with a value from its supplier before using it.
