# Third-party material

The MIT license in `LICENSE` covers the first-party code in this repository. The items below have their own terms.

| Item | In this repository? | Terms and use |
| --- | --- | --- |
| PyTorch, NumPy | No, installed as dependencies | Their own licenses |
| CLUTRR stories (Sinha et al., 2019) | No | CC BY-NC 4.0. NT3 training data, sentence templates and NT3 checkpoints are derived from CLUTRR, so they are not distributed here and the non-commercial term applies to them |
| CLUTRR vocabulary | The twenty kinship words and their type names in `src/ergt/nt3/kinship.py` follow the CLUTRR lexicon | Credit CLUTRR when you reuse that table. Its composition rules are not copied: `derive_type_rules` reads them from data that you supply |
| GloVe 6B vectors (Pennington et al., 2014) | No | Public Domain Dedication and License. The 50,000-word subset used by NT3 is a local input |

A3 problems are produced by this repository's own generator. They contain no third-party text.
