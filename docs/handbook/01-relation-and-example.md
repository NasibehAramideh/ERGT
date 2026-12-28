# 01. What is a relation, and what is an answer?

## The smallest unit

A relation is a directed, typed link between two symbols. In the A3 task a fact looks like this:

```text
node_320 shifts node_173 action_11 cone_open transport_100 deficit_0 terminal_100 ;
```

Source, relation word, target, then five conditions. Following the fact changes a counter with three values, the *register*:

| Word | id | Name in code | Adds to the register |
| --- | --- | --- | --- |
| `raises` | 1 | `plus_one` | 1 |
| `shifts` | 2 | `plus_two` | 2 |
| `keeps` | 3 | `hold` | 0 |

```math
r' = \left(r+\Delta_{\lambda}\right)\bmod 3,\qquad \Delta=(\Delta_1,\Delta_2,\Delta_3)=(1,2,0)
\tag{1.1}
```

The generator writes the same three relations as rotations of three objects. Composing rotations and adding modulo 3 give the same result, so the order of the additions does not matter. The order of the facts on the path still matters, because the target of one must be the source of the next.

## The example used in every chapter

`examples/a3/base.txt` has 123 tokens and ten facts in mixed order. The question starts at `node_117` with register 0. Candidate A is `node_31` and candidate B is `node_0`. Both ask for register 0.

```text
A  node_117 -keeps-> node_402 -shifts-> node_505 -keeps-> node_282 -raises-> node_31   0+2+0+1 = 3 = 0 mod 3   cost 11+15+11+11 = 48
B  node_117 -keeps-> node_320 -shifts-> node_173 -raises-> node_3  -keeps->  node_0    0+2+1+0 = 3 = 0 mod 3   cost 11+11+11+11 = 44
```

Both paths are valid. B is cheaper by 4, more than the margin 0.2. The answer is `candidate_b`.

Now replace `shifts` by `keeps` in `node_320 shifts node_173`. Path B ends with register 1 and is no longer an answer. A wins at 48, although no price changed.

This gives the shape of the whole system:

```math
\text{text}\;\xrightarrow{\ \text{reader, learned}\ }\;\text{list of facts}\;\xrightarrow{\ \text{solver, fixed}\ }\;\text{answer or abstention}
```

Chapters 02 to 07 build the first arrow. Chapter 08 is the second.

## Limits

The fact on token positions 58 to 66 is the one followed in later chapters. Its small geometric numbers there are illustrative, because no trained weights are in the repository. The costs, positions and decisions are real.

## Where to look

| Concept | file:function | Check | Status |
| --- | --- | --- | --- |
| Register step (1.1) | [core/data_schema.py:apply_relation](../../src/ergt/core/data_schema.py#L408) | `python -m unittest tests.test_handbook_formulas.Decision.test_register_step` | Demonstrated, exact |
| Rotation form | [a3/prototype_benchmark.py:compose](../../src/ergt/a3/prototype_benchmark.py#L35) | `python -m unittest tests.test_handbook_formulas.Decision.test_register_step` | Demonstrated, exact |
| Fact parser of the generator | [a3/prototype_benchmark.py:parse_raw](../../src/ergt/a3/prototype_benchmark.py#L222) | `python -m unittest tests.test_handbook_formulas.Decision.test_worked_example_and_the_infeasible_shortcut` | Demonstrated, this example |
| Worked example | [a3/replay.py:replay](../../src/ergt/a3/replay.py#L14) | `python -m ergt replay examples/a3/reading_base.json` | Demonstrated, saved reading |
| Edit of one word | [a3/reference_solver.py:edit_fact](../../src/ergt/a3/reference_solver.py#L48) | `python -m unittest tests.test_handbook_formulas.Decision.test_worked_example_and_the_infeasible_shortcut` | Demonstrated, this example |
