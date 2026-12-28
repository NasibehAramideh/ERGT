# 10. What would have changed the answer?

## Three questions, three tools

| Question | Tool | Needs weights |
| --- | --- | --- |
| Does the listed evidence give this answer? | Replay | No |
| Does the answer follow a change in the text? | Edit one fact and read again | Yes |
| Which internal part mattered? | Intervention | Yes |

### Replay

A saved reading lists every admitted event with its endpoints, word and costs. Replay runs chapter 08 on that list. If it reproduces answer and costs, the decision step is explained completely. If a fact in the list is wrong, the error lies in reading.

**Demonstrated, A3 development data.** A separately written solver reproduced all 2,304 decisions with both costs, including the wrong ones ([counts](https://github.com/jalaljafari2009/ERGT-R1/blob/da7d93f3bb93b9b4c30e872642e183e3ce4dbcfd/evidence/E9_decision_replay.csv)).

### Edit

Of 2,173 one-fact edits to problems that were solved at first, 485 changed the correct answer. The model followed all 485 and kept the other 1,688 ([counts](https://github.com/jalaljafari2009/ERGT-R1/blob/da7d93f3bb93b9b4c30e872642e183e3ce4dbcfd/evidence/E9_fact_edits.csv)). Scope: short development problems and the listed edit types.

### Rivals

The gap is

```math
\gamma=\lvert C(A)-C(B)\rvert
\tag{10.1}
```

In the example $\gamma=4$. To ask whether fact $f$ carries the answer, solve twice:

```math
\mathrm{pivotal}(f)=\mathbf 1\left[\mathrm{answer}(\mathcal F)\neq\mathrm{answer}(\mathcal F\setminus\{f\})\right]
\tag{10.2}
```

Removing `node_320 shifts node_173` moves the example from B to A. Removing an unrelated fact changes nothing. This is dependence inside the model, not proof about the world. If two facts each support a separate cheapest path, neither is pivotal alone.

The solver returns costs and a choice. It does **not** return the winning path, the reader stores `path_witness: null`, and rivals beyond the best cost per candidate are not listed.

## Interventions change more than their name says

| Name | What the code does on A3 | Trap |
| --- | --- | --- |
| `random_geometry` | Replaces nonzero edge weights by random numbers | The mesh floor is added afterwards |
| `no_phi` | Sets $\Phi=1$ | |
| `no_memory_geometry` | Uses $E^{(k)}=Y^{(k)}$ | Also sets transmission to 1 for events that leave the source |
| `no_transport` | Sets every event's transmission to 1 | Does **not** stop neighbour transport of the field |
| `drop_world_6` | Zeroes world 6 | Also removes its map $V_6$ from (2.3), so $\psi$ changes even in ERGT |
| `no_multiscale_backbone` | Removes mesh links and floor from the closure | |

On the substrate alone, as in the text reader, `no_transport` does stop transport between tokens. One name, two meanings.

**What randomising edges shows.** For ERGT on A3 it cannot change a decision: the field does not see edges (02), rounding removes the correction (07) and the mesh opens the gate (07). The record agrees, with 1,021 of 1,024 long problems solved in both conditions ([record](https://github.com/jalaljafari2009/ERGT-R1/blob/da7d93f3bb93b9b4c30e872642e183e3ce4dbcfd/evidence/E2_A3.csv)). With neighbour transport the same change drops 964 to 360. So "the learned edge weights decide the A3 answer" would be a false statement for ERGT and a fair one for the transport variant. On text the picture differs, see chapter 11.

## Where to look

| Concept | file:function | Check | Status |
| --- | --- | --- | --- |
| Replay | [a3/replay.py:replay](../../src/ergt/a3/replay.py#L14) | `python -m ergt replay examples/a3/reading_edited.json` | Demonstrated, saved readings |
| Reading record | [a3/reader.py:A3Reader.describe](../../src/ergt/a3/reader.py#L102) | See `docs/INTEGRATION.md` | Implemented, needs weights |
| Abstention cause | [a3/eval_checkpoint_rules.py:abstain_cause](../../src/ergt/a3/eval_checkpoint_rules.py#L69) | Read the function | Implemented |
| Blocked candidate | [a3/eval_checkpoint_rules.py:candidate_blockers](../../src/ergt/a3/eval_checkpoint_rules.py#L81) | Read the function | Implemented |
| Edge interventions | [core/physics_core.py:PhysicsNativeSubstrate._intervene](../../src/ergt/core/physics_core.py#L328) | `python -m unittest tests.test_handbook_formulas.Geometry.test_local_field_does_not_see_the_edges` | Demonstrated, untrained model |
| Event interventions | [core/native_solver.py:_selected_event_fields](../../src/ergt/core/native_solver.py#L969) | Read the branches | Implemented |
| Pivotal fact (10.2) | [a3/reference_solver.py:reference_solve](../../src/ergt/a3/reference_solver.py#L14) | `python -m unittest tests.test_handbook_formulas.Decision.test_pivotal_fact` | Demonstrated, this example |
| All minimal proofs, joint failure sets | None | None | Proposed |
