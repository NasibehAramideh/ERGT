# ERGT

**Long-chain relational reasoning with decisions you can trace, without query-key-value attention.**

Multi-step questions are hard for two reasons. Accuracy tends to collapse when the chain gets longer than the training examples, and when an answer is wrong, nothing shows which step failed. ERGT is built around both problems.

It reads a token sequence, builds a geometry over the tokens, and uses it to extract an explicit list of facts. An exact solver then composes those facts into an answer, or abstains when no valid chain exists. Reading is learned; composition is computed. So the reasoning can run longer than the training chains, and every decision rests on a list you can print, edit and recompute.

## Long reasoning

ERGT separates reading from chaining. The network does not have to carry a long chain in its hidden state: it reads each fact and keeps its endpoints connected in the graph, and the solver joins the facts, up to 40 steps. A longer question therefore adds more facts to read, not a deeper computation to learn.

- **Distant facts stay connected.** A multiscale mesh and a multi-step closure link tokens that are far apart in the text, so a fact can be admitted wherever it appears.
- **Steps combine exactly.** The solver tracks the state and cost of every chain and compares whole chains, so no approximation error builds up from step to step.
- **A broken chain is visible.** When the facts that were read do not support an answer, the solver abstains instead of guessing.

The remaining risk is in reading: a misread fact can still give a wrong answer, and branching problems are harder than single chains.

## Traceable decisions

An ERGT answer comes with the facts it was computed from: source, relation, target, cost, the position of each in the text, and the checks that admitted it. Take the problem in [`examples/a3`](examples/a3). It asks which candidate can be reached from `node_117` with the register back at 0, at the lowest cost. `keeps` adds 0 to the register, `raises` adds 1 and `shifts` adds 2, modulo 3. These are the two chains in the facts that the trained model read:

```text
candidate_a  node_117 -keeps-> node_402 -shifts-> node_505 -keeps-> node_282 -raises-> node_31   cost 11+15+11+11 = 48
candidate_b  node_117 -keeps-> node_320 -shifts-> node_173 -raises-> node_3  -keeps->  node_0    cost 11+11+11+11 = 44   <- chosen
```

Now change one word of the text, `node_320 shifts node_173` to `node_320 keeps node_173`. The second chain ends with the register at 1, so it is no longer valid. The model reads the changed fact and the answer moves to `candidate_a`, at cost 48. You can see which fact moved the answer, and why.

This makes four things possible:

- **Recompute** a decision from the listed facts, without the network.
- **Edit** a fact in the text and see whether, and why, the answer changes.
- **Locate** an error by checking the facts against the text one by one. The solver adds no hidden step.
- **Withhold** an answer when the chain is incomplete.

The trace covers the path from facts to answer. It does not explain why the network read a fact the way it did. The solver returns the costs and the choice, not the winning chain; the chains above were followed from the listed facts.

## What it does

```text
tokens -> field state psi -> pair measurements -> eight connection laws, Phi gate
       -> edge weights with memory -> sparse graph -> lengths, cone, action
       -> events (source, relation, target, costs) -> exact solver -> answer or abstain
```

| Stage | Learned | Fixed by design |
| --- | --- | --- |
| Field state | Token embedding, projection, field update | Three field steps, sinusoidal positions |
| Pair measurements | Projections used for coherence and reconstruction | Which quantities are measured |
| Connection laws | Scale and bias of each law | The form of the eight laws and of the Phi gate |
| Graph | Edge weights | Top-16 sparsity, a dyadic mesh of links between positions, cone test |
| Events | Which tokens state a fact, the relation, and the cost fields | Endpoints are the neighbours at -1 and +1, bound by exact token identity |
| Decision | Nothing | Costs are rounded to a grid; the solver is exact |

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains each stage with diagrams and tensor shapes.

## Install

Python 3.10 or newer and PyTorch 2.4 or newer. A CPU is enough for inference.

```bash
pip install -e .
```

Without network access, use an environment that already has PyTorch and either run `pip install --no-build-isolation --no-deps -e .` or set `PYTHONPATH=src`.

## Try it

This needs no weights. It recomputes a decision from facts that a trained model read earlier:

```bash
python -m ergt replay examples/a3/reading_base.json
```

With a trained checkpoint, read the text itself:

```bash
python -m ergt read --checkpoint /path/to/checkpoint.pt --text-file examples/a3/base.txt
```

```python
from ergt.a3.reader import A3Reader

reader = A3Reader.from_checkpoint("/path/to/checkpoint.pt")
reading = reader.read(open("examples/a3/base.txt").read())
print(reading.answer)          # candidate_a, candidate_b or abstain
for event in reading.events:   # the facts behind the answer
    print(event["source"]["token"], event["relation"]["surface"], event["target"]["token"], event["action"])
```

Weights are not in this repository. [docs/DATA_AND_MODELS.md](docs/DATA_AND_MODELS.md) says how to supply or train them.

## Two model configurations

| Name | Name stored in A3 checkpoints | Difference |
| --- | --- | --- |
| **ERGT** | `kernel_identity` | In the field update each token receives its own projected value. The graph is still built and used to admit events |
| **ERGT + neighbour transport** | `ergt` | Projected values also move along the admissible links |

Take care with the stored names: `ergt` in a checkpoint is the second configuration. The readers report the full name in `model.family`. `kernel_qk` (learned query-key weights) and `kernel_random` are controls. `kernel_mix25` and `kernel_mix50` are graded transport.

## Related repositories

| Repository | What it holds |
| --- | --- |
| This one | The engine under active development: model, readers, training, evaluation, optimized closure, experiments |
| [ERGT-R1](https://github.com/jalaljafari2009/ERGT-R1) | A frozen package with the comparison models, the registered study, checkpoints, result rows and `verify.py`. It has its own license |
| [NovoXpertAGI](https://github.com/jalaljafari2009/NovoXpertAGI) | A graph brain that uses readings like these: persistent memory, learned rules, questions and withdrawal |

The solvers and the NT3 reader here come from the same line of code as ERGT-R1. Numerical equality with the engine of the original registered study has not been shown, so use ERGT-R1 to check published numbers and this repository to build on the engine.

## What is reference and what is not

| Part | Where | Status |
| --- | --- | --- |
| Reference model, readers, training and evaluation | `src/ergt/core`, `a3`, `nt3` | Reference |
| Frontier closure, a faster form of the multi-step closure | `src/ergt/optimized` | Validated: every returned value equals the reference. Opt-in |
| Lean inference, regional reading and updating, other connection laws | `experiments` | Experimental |

```python
from ergt.optimized import frontier_closure

with frontier_closure():
    reading = reader.read(text)
```

## Benchmarks

| Benchmark | Input | Support here |
| --- | --- | --- |
| A3 | Symbolic facts and a two-candidate question, 2 to 32 steps | Generator, training, evaluation, reader and replay |
| NT3 | English kinship stories, 2 to 12 relations | Training, evaluation and reader. Data and vectors are local inputs |
| Original benchmark | Matched symbolic problems, 1 to 32 steps | Settings only (`src/ergt/configs/original_benchmark.json`). Its training code and results are not included |

[docs/REPRODUCE.md](docs/REPRODUCE.md) has the commands, splits and seeds.

## Limits

- The readers process their own benchmark formats. Neither reads source code or general text.
- Training needs labelled facts. It has not been shown to learn A3 from answers alone.
- Memory grows with the square of the input length. A3 models accept at most 768 tokens.
- An answer is only as good as the facts that were read. A misread fact can give a confident wrong answer.

[docs/LIMITATIONS.md](docs/LIMITATIONS.md) covers these and other known failure modes.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Foundations handbook](docs/handbook/README.md): 50 formulas, each with its place in the code and a check
- [Integration contract](docs/INTEGRATION.md)
- [Data, weights and their terms](docs/DATA_AND_MODELS.md)
- [Training and evaluation](docs/REPRODUCE.md)
- [Limitations](docs/LIMITATIONS.md)
- [Experiments](experiments/README.md)
- [Third-party material](THIRD_PARTY.md)
- [How to contribute](CONTRIBUTING.md)

## License

MIT, copyright (c) 2026 Jalal Jafari. See [LICENSE](LICENSE), and [THIRD_PARTY.md](THIRD_PARTY.md) for material under other terms.
