# Integration contract

For a program that calls ERGT from its own code. Pin the full Git commit you link to and report it with your results.

## Identity

| Item | Value |
| --- | --- |
| Package | `ergt` 0.1.0, source under `src/` |
| Python | 3.10 or newer; checked on 3.13.10, Windows, CPU |
| Dependencies | `torch>=2.4`, `numpy`; exact checked versions in `requirements.lock.txt` |
| Network | None at run time |
| Offline setup | Add `src/` to `PYTHONPATH` in an environment that has PyTorch |

## What each component can read

| Component | Input | Reads code? | Needs |
| --- | --- | --- | --- |
| `ergt.a3.reader.A3Reader` | A3 problem text | No | A3 checkpoint |
| `ergt.nt3.reader.NT3Reader` | Kinship story, genders, question | No | NT3 checkpoint, word vectors |
| `ergt.a3.replay.replay` | Saved A3 reading | No | Nothing, not even PyTorch |
| `ergt.a3.constrained_replica.constrained_replica` | List of typed facts with costs | No | Nothing |

**No component reads source code or repository structure.** A program that extracts facts from code by other means can pass them to the solver, but it must then report its own extractor as the reader, not ERGT.

Replay is not inference. It starts from facts that were read earlier.

## A3 reader

```python
from ergt.a3.reader import A3Reader, UnsupportedInputError

reader = A3Reader.from_checkpoint(path, device="cpu")   # ERGT or ERGT + neighbour transport
reading = reader.read(raw_text)                          # A3Reading
record = reading.to_dict()                               # JSON-compatible
```

`read` needs only the text. It takes no label, parsed graph or gold answer. Keep one reader and call it repeatedly; it holds no state between calls. Set the thread count yourself with `torch.set_num_threads`.

### Input

Whitespace-separated tokens, at most 768:

```text
nodes node_1 node_2 ... ; facts
node_1 shifts node_2 action_11 cone_open transport_100 deficit_0 terminal_100 ;
...
query source node_1 candidate_a node_7 boundary_a keeps candidate_b node_9 boundary_b raises [...]
```

`examples/a3/` has three complete problems.

### Output, schema `ergt.a3.reading/1`

| Field | Meaning |
| --- | --- |
| `model.family` | `ERGT` or `ERGT + neighbour transport`. Report this, not `stored_variant` |
| `model.stored_variant`, `seed`, `checkpoint_sha256` | Identity of the weights. The stored value `ergt` means **ERGT + neighbour transport** |
| `question` | Predicted source, two candidates and the boundary state asked for at each |
| `events[]` | Predicted facts: `event_id`, `anchor`, `source`, `relation`, `target`, costs, `presence`, `admitted`, `admission_checks` |
| `events[].source`, `.target` | Direction of the fact. `position` is the first occurrence of the symbol in the text; `anchor` is where the fact is stated |
| `events[].action` | Cost on the solver's grid; `action_unrounded` is the value before rounding |
| `solver` | Rule and thresholds used |
| `decision.answer` | `candidate_a`, `candidate_b` or `abstain` |
| `decision.candidate_costs` | Least valid action per candidate, `null` if it has no valid path |
| `decision.abstain_cause` | `both_candidates_unsupported`, `tie_within_action_margin`, `other`, or `null` |
| `decision.path_witness` | Always `null`: the solver does not return the winning path |
| `unavailable` | Fields this version cannot supply |
| `status` | Events are `predicted`, never verified. `verified` is always `false` |

`event_id` is a slot number. It is valid within one reading only. To connect events of two readings, compare the source, relation and target tokens and the anchor position.

The solver uses only events with `admitted: true`. The others are listed to show why they were left out. Events below the presence threshold are not listed.

### Errors

| Condition | Result |
| --- | --- |
| Not A3 text, or more than 768 tokens | `UnsupportedInputError`, a `ValueError` |
| Missing file | `FileNotFoundError` |
| Weights that do not fit the model | `KeyError` or `RuntimeError` |
| No valid path, or costs too close | Normal result with `answer: "abstain"` |

Do not treat an abstention as an error, or an error as an abstention.

## Reference invocation

```bash
python -m ergt read --checkpoint CHECKPOINT --text-file examples/a3/base.txt --out reading.json
python -m ergt replay reading.json
```

Expected answers, for ERGT with seed 21101:

| Input | Answer | Why |
| --- | --- | --- |
| `examples/a3/base.txt` | `candidate_b` | Cheapest valid chain |
| `examples/a3/edited.txt` | `candidate_a` | One relation word differs from the base |
| `examples/a3/unsupported.txt` | `abstain` | No candidate can be reached |

`examples/a3/reading_*.json` holds the full expected records. `checkpoint_sha256` is `null` there; a real reading fills it in. Without weights, `python -m ergt replay examples/a3/reading_base.json` exits with 0 when the saved decision is reproduced.

## NT3 reader

```python
from ergt.nt3.reader import NT3Reader

reader = NT3Reader.from_checkpoint(path)
record = reader.read("[Ava] went to the park with her brother [Ben].", {"Ava": "female", "Ben": "male"}, ("Ava", "Ben"))
```

The answer says what the second person of the question is to the first. The schema is `ergt.nt3.reading/1`. Each event says that `target` is the `relation` of `source`. The reader usually returns both directions of a stated fact, so one sentence can give two events. Events have a source, relation, target and anchor, but no admission or cone fields: NT3 does not use the A3 admission rule. `decision.status` gives the reason for an abstention. The word vectors must be at `$ERGT_HOME/nt3/data/word_vectors/glove.6B.100d.top50k.pt`.

## Selecting a small set of facts

ERGT has no option that limits the answer to a chosen number of facts. You can remove facts from a saved reading (set `admitted` to `false`) and call `replay`. This tests whether the remaining facts are enough for the solver. It is not a feature of the trained model, so report it as your own selection step.
