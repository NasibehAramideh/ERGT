# T42 · Open Reader for ERGT

Work in progress for [NovoXpertAGI #43](https://github.com/jalaljafari2009/NovoXpertAGI/issues/43).
Researcher account NasibehAramideh. Baseline ERGT 2521e53d143b6b25aabc5fa017c09344e0c857ac on main, initially clean. ERGT has CONTRIBUTING.md and THIRD_PARTY.md and no separate SECURITY.md in this revision. The frozen reader predicts stated edges. The typed solver answers the query. This experiment asks whether training the same reader on fresh synthetic sentences can support an independently reusable release.

## GPU smoke test

Use the paired T42_Tiny.ipynb and T42_inputs.zip. Select a GPU runtime in Colab, run the one cell and upload the inputs ZIP when prompted. The notebook verifies the whole upload, runs the upstream tests, validates the data, then invokes the prescribed Tiny command. No credentials, external storage, downloads of benchmarks or training checkpoints are needed. Colab uses the bundled src via PYTHONPATH and the runtime's installed CUDA PyTorch and NumPy. A new temporary directory isolates each run. Keep the result ZIP before disconnecting. Failure after unpacking also produces a ZIP. Neither archive exports a trained model.

Read audit/REPORT.md with the per-row CSVs, timings, hardware samples, package versions, settings and logs. GPU samples are device-wide readings every roughly 0.5 seconds, not allocator peaks. Timing boundaries use wall time at log lines. Do not extrapolate full training time directly from a four-example smoke batch. A numerical GPU estimate must await measurements.

**Stop after Tiny.** Review with the researcher and issue owner before any long run. No full training or final test results exist. The requested four runs, panel and summary evaluation, average and worst seed, external checkpoint custody, license review of future weights and pull request remain pending. No final evaluation panels have been inspected. The test frames are frozen.

## Independent preparation

Use a fresh environment and a new work directory outside the repository. The bundled vectors avoid serialization differences between PyTorch versions. The preparation below was checked on Windows x64 with Python 3.14.11, PyTorch 2.16.0+cpu and NumPy 2.6.0. For GPU execution use a compatible CUDA PyTorch distribution. The baseline lock file documents another environment.

```bash
export ERGT_HOME="$(mktemp -d)"
python -m pip install -e .
python -m unittest discover -s tests
python experiments/open_reader/build.py
curl -fL https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip -o "$ERGT_HOME/glove.6B.zip"
python experiments/open_reader/vec.py "$ERGT_HOME/glove.6B.zip"
python experiments/open_reader/bundle.py "$ERGT_HOME/colab"
python experiments/open_reader/stage.py
```

The last command requires CUDA. On a CPU-only machine use the explicit diagnostic flag `--cpu-smoke` instead. Use a fresh home each time. To reuse the prepared inputs, extract a new copy of T42_inputs.zip and point ERGT_HOME to its home directory. Launch stage.py from the extracted ERGT directory with its src on PYTHONPATH. Repacking needs a Git clone containing the pinned commit.

The source integrity suite compares the exact original blobs of data.py and wordvec.py. Stage verifies all five files against sha256.json, copies src/ergt to ERGT_HOME/reader_src and substitutes only the three EXPECTED_SHA256 values there. PYTHONPATH selects that copy for both the tests and subprocess. Byte-different files fail closed. To reproduce the registered vector bytes, use the preparation version of torch.save, the original basename and the first 50,000 lines of glove.6B.100d.txt as float32. No reference files or registered experimental results change.

The runner forces ERGT_NT_TINY=1 and checks the 20-step recipe before executing

```bash
ERGT_NT_TINY=1 python -m ergt.nt3.run_all --models ergt_identity --seeds 21101
```

Do not run that command outside the isolated staged environment. The existing protocol chooses the shipped settings, batch 4, warm-up 5, first 200 training rows, and at most 40 validation rows. The checkpoint is local to nt3/results/_tiny_final/ergt_identity/seed_21101. Only smoke runs are allowed by this launcher.

## Data and proof

Original English frames in frames.json expand across 16 stated relations and two source genders. The two same-gender spouse combinations cannot arise in build_family. Each of 30 feasible keys has 20 training frames, 8 independent validation frames and 8 further test frames. The generator's train/test JSON contains only those two pools. A separate validation pool generates validation.csv. Pronouns encode the source gender and every sentence states the relation of B to A. Names are fictional labels reused across splits. ERGT replaces identities on presentation. This design tests limited English wording variation in familiar family structures.

Seeds and counts are in config.json. At each of lengths 2, 3 and 4 we generate 1,200 training and 200 validation stories. The training order interleaves lengths. Validation is grouped by length because the upstream Tiny stride of 15 otherwise samples only length 2. The initial CPU diagnostic showed that issue. The second diagnostic changed only validation order and its digest. No hyperparameter or test panel was used to make this correction.

Rules have the form (x,y) → z on distinct endpoints. The last endpoint determines the gender of z. Enumerate every connected two-edge triple in 12 build_family samples with seed 42000, recording absent relations as counterexamples. Accept only observed singletons that also occur in the structural allowlist SAFE. The finite check alone cannot prove a rule. The allowlist follows these invariants of this specific generator.

* Spouses have exactly the same children and grandchildren. A child's other parent is the spouse. A spouse's parent is a parent-in-law. Applying spouse twice returns the original person.
* Distinct children of the same couple have the same parents, grandparents and parents' siblings. They are siblings. Their children are nieces or nephews of the other sibling. Moving to another sibling of a niece or nephew preserves that relation.
* A child's child is a grandchild. A child's niece or nephew is another child's child. A grandchild's aunt or uncle is a sibling of the linking child, since only the born member of a couple can have recorded siblings. A niece or nephew's other aunt or uncle is therefore a sibling of the starting person.
* Parents of parents and parents of a parent's sibling are grandparents. The spouse of a recorded grandparent is the other grandparent on that side.
* A child's spouse is a child-in-law. Their children are grandchildren, their spouse is the child, and their other parent-in-law is the starting person's spouse. A parent's parent-in-law is the other parent's parent.

Each proof is a deterministic binary reduction of adjacent path intervals in postorder. Each step is a one-entry dictionary mapping a result triple to two input triples using entity indices. Check every proof edge against the actual family. Reject chains without a forward proof. Of 30 allowed rules, 25 occur in training proofs. Only the rules re-derived from train.csv are used for validation and by ERGT at runtime. The builder never calls the benchmark data preparation path.

The tests reparse every row, use _checked, compare both directions and gender, check name membership, chain length, endpoint consistency, solver output and proof state, exercise corruptions, verify split separation and test missing predictions. The dev panels remain upstream-generated. A removed edge makes the query unanswerable. Every emitted answer on such a row is an error. A tie or no_path is an abstention. An absent or malformed prediction is missing. Report each category against all expected IDs by length. Upstream train.summarise double-subtracts correct abstentions for removed links. Preserve the raw logs and recount from rows.csv with report.counts.

## Measured local diagnostics

Initial dependency failure on Windows produced six import errors due to a missing Microsoft Visual C++ runtime. After installing the signed redistributable, 41 baseline tests passed with a tensor conversion warning. The editable build also warned about deprecated license metadata. Five new tests passed. No NVIDIA GPU, VRAM or CUDA was available. The second CPU diagnostic started with 33.41 GiB free, used 5,127,215 parameters and took 71.566 s including startup and evaluation. Mean training step time was 2.5013 s. Both CPU runs abstained throughout. The final validation denominators were 14, 13, 13, with 9 answerable development cases and 6 removed-link development cases. Zero right answers, zero wrong answers, 55 abstentions, zero missing. Only the last 6 abstentions were correct behavior. This smoke result cannot establish useful accuracy. Local logs are outside Git in the CPU review archive.

## Provenance and scope

The new code, synthetic frames, name lists and generated text are offered under the accompanying MIT license to the extent rights are held. OpenAI Codex assisted in drafting the sentences and implementation. No CLUTRR stories, patterns or checkpoints were consulted. Credit Sinha et al. (2019) for the existing relation vocabulary in ERGT. The MIT notice of Jalal Jafari remains with upstream code. See also THIRD_PARTY.md.

* [Stanford GloVe](https://github.com/stanfordnlp/GloVe#download-pre-trained-word-vectors), Pennington, Socher and Manning (2014). Pretrained vectors have a [PDDL dedication](https://opendatacommons.org/licenses/pddl/1-0/). The Apache license for the software is separate. The [archive digest](https://huggingface.co/stanfordnlp/glove/blob/main/glove.6B.zip) is pinned in config.json.
* [OpenAI terms](https://openai.com/policies/row-terms-of-use/) and [business terms](https://openai.com/policies/services-agreement/) address output rights, non-uniqueness and restrictions on competing models. The task is narrow family-edge classification. Account-specific terms and third-party rights require review before public weight release. No exclusive authorship or blanket permission for downstream uses is asserted.
* [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) and [NumPy](https://numpy.org/doc/stable/license.html) retain their notices. The installed torch wheel declares Apache-2.0, Apache with LLVM exception, BSD-2/3-Clause, BSL-1.0, ISC, MIT and Zlib. NumPy declares BSD-3-Clause, 0BSD, MIT and CC0. Local dependencies filelock, setuptools and pip declare MIT, typing_extensions PSF-2.0, fsspec, networkx, MarkupSafe, Jinja2, sympy and mpmath BSD family. Python has PSF terms. No interpreter, dependency wheels, drivers or Colab runtime are redistributed. Colab runtime versions and their terms may vary. Check the actual environment before publishing.
