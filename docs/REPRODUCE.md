# Training and evaluation

Set `ERGT_HOME` to a directory outside the repository first. Relative run paths are resolved against it.

## A3

```bash
python -m ergt.a3.a3_dataset                 # four seeds, five splits each
python -m ergt.a3.a3_train --seed 21101 --out runs/ergt/seed_21101
python -m ergt.a3.a3_eval --run-dir runs/ergt/seed_21101 --split dev_short --out runs/ergt/seed_21101/eval
```

| Split | Steps | Rows per seed | Use |
| --- | --- | ---: | --- |
| `train` | 2, 4, 6, 8 | 384 | Training |
| `dev_short` | 4, 8 | 192 | Model selection |
| `dev_long` | 16, 32 | 384 | Monitoring only |
| `test_id` | 4, 8, 16, 32 | 768 | Final test |
| `test_ood` | 4, 8, 16, 32 | 768 | Final test on branching graphs |

Seeds: 21101, 22307, 23509, 24733. Each seed has its own data, vocabulary and model. The loader opens a split only for its stated purpose. `python -m ergt.a3.fresh_splits make` builds two more test panels from new seeds.

The trainer's default is ERGT with the reference recipe in `src/ergt/configs/a3_reference.json`. Use `--variant ergt` for ERGT + neighbour transport. The reference runs used a GPU; `--smoke` with a small `--steps` checks the pipeline and marks the run as not eligible for evaluation.

`a3_eval` requires `--out` and skips results that already exist there, so give a short check its own directory. `--limit N` evaluates N rows of `dev_short`. `--interventions` runs the model with one part changed, for example `random_geometry` or `no_multiscale_backbone`.

Report abstentions and wrong answers separately, and give the lowest seed next to the mean.

## NT3

```bash
python -m ergt.nt3.build_data                # after placing the CLUTRR files
python -m ergt.nt3.run_all --models ergt_identity --seeds 21101
python -m ergt.nt3.evaluate panels
python -m ergt.nt3.evaluate summary
```

`ergt_identity` is ERGT, `ergt` is ERGT + neighbour transport, and `ergt_identity_noedge` is ERGT trained without edge weights in the relation reader. `arm_b`, `arm_a_s1` and `arm_a_s3` are Transformer comparisons. Training stories have 2 to 4 relations; test panels go up to 12.

The chosen settings are in `src/ergt/configs/nt3_settings.json`. They were tuned per model, so `physics_weight` is 0.1 for ERGT and 0.5 for the version without edge weights. Keep that difference in mind when comparing the two. `python -m ergt.nt3.tune` repeats the search.

## Checks

```bash
python -m unittest discover -s tests                          # no weights needed
python tests/check_variants.py --checkpoint CHECKPOINT        # variants against the reference
```

The second command makes its own problems and compares outputs byte by byte. It needs Git and takes a few minutes on a CPU.

## What can be reproduced from this repository

| Result | Possible here? |
| --- | --- |
| Saved example decisions | Yes, without weights |
| A3 training and evaluation of both ERGT configurations | Yes. Data is generated; each seed needs its own training run |
| Interventions on fixed weights | Yes, with `a3_eval --interventions` |
| NT3 training and evaluation | Yes, after you supply CLUTRR and the word vectors |
| Comparison models on A3, threshold and forward-cost studies, the registered study | Not here. Code, rows and checkpoints are in [ERGT-R1](https://github.com/jalaljafari2009/ERGT-R1) |

Training was not repeated with this package. Inference was compared with the research code and was byte-equal on the checked cases.

## Original benchmark

`src/ergt/configs/original_benchmark.json` records the settings of the first study, which used a wider model, neighbour transport and the original decision rule. This repository does not contain its runner, so its results cannot be reproduced from here.
