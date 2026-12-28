# 12. What does it cost, and what must a memory add?

## Cost of one reading

| Step | Work | Memory |
| --- | --- | --- |
| Pair measurements, laws, edges | $3\cdot O(n^2)$ times 8 worlds | $O(8n^2)$ per stored field, and $64n^2$ while distances are computed |
| Two-step reconstruction $\bar T^2$ in (2.5) | $3\cdot O(n^3)$, a dense product | $O(n^2)$ |
| Closure | Up to 40 steps, at most 80 events, about 36 links per node, 4 usable worlds of 8 | Linear in events, worlds and tokens |
| Solver | Small, on admitted facts | Small |

The closure's event count stops growing at 80. The cubic term has a small constant and does not dominate at the lengths measured. Asymptotically, time is cubic and memory quadratic.

**Demonstrated, one machine, 2 CPU threads, median of 3** ([record](https://github.com/jalaljafari2009/ERGT-R1/blob/da7d93f3bb93b9b4c30e872642e183e3ce4dbcfd/evidence/E7_scaling.csv)): 176 ms at 123 tokens, 391 ms at 249, 1,520 ms at 510 and 4,650 ms at 1,023. On one L4 GPU a 4,092-token input did not fit in memory. A Transformer encoder of the same study was much faster. ERGT is not a speed improvement.

Using ERGT instead of neighbour transport does not save this work. The graph is still built.

## Faster without changing the result

`frontier_closure` relaxes only links whose source changed in the last step. Distances only fall and reach only rises, so a link with an unchanged source has already had its effect. Minimum and maximum are exact in floating point, so the results are equal and not only close. It saves time in the closure and nothing in the pair measurements.

Status: Demonstrated, equal outputs in the test and through `tests/check_variants.py` with a checkpoint. Lean inference returns fewer fields and is Experimental.

## Keeping geometry between readings

`experiments/persistent_geometry` splits an input into regions that share entities, keeps each region's result and recomputes only regions near an edit. Its ledger stores at most one observation per origin and key, with weight $q$:

```math
\bar E(\text{key})=\frac{\sum_{o}q_oE_o}{\sum_oq_o}
\tag{12.1}
```

Repeating an origin replaces its entry and adds no weight. Withdrawing it removes its share. The pilot can also add $\frac1{16}$ of a stored state to a shared entity before $f_\psi$ in (2.2).

Status: Experimental, checked on a few A3 problems. Whether stored geometry improves later *readings* is Open.

## The hand-over

ERGT ends with a list of facts for one input, a decision and the reasons for it. Then it forgets. The NovoXpertAGI brain is a persistent memory on top of such readings. It lives in a separate project. This is what the interface offers and what the memory has to add:

| After one ERGT reading we have | A persistent graph must add | Why |
| --- | --- | --- |
| Symbols equal by string, inside one input | Entities with a scope | The same string can name two things in two texts |
| Facts with a position in the text | Facts with an origin: source, version, reader and weights | A copy is not a second witness |
| Predicted facts, `verified: false` | A separate state for checked, disputed and withdrawn facts | A reading must not confirm itself |
| Uncalibrated scores | A rule for when a fact may be used | `presence` is not a probability |
| Best cost per candidate | All supporting paths, or a note that the list is incomplete | Withdrawing a fact must keep answers that have other support |
| An abstention cause | What evidence would reopen the case | Otherwise the gap cannot guide a question |
| Fixed composition rules | Rules with evidence, tests and withdrawal | Learned rules can be wrong |
| Edge memory for three steps | Memory that survives a restart and can be undone | (5.1) resets for every input |

A minimal condition for using a stored rule $\rho$ in scope $\mathcal S$ is

```math
\mathrm{active}(\rho)=\mathbf 1\left[\exists\,G\in\mathrm{supports}(\rho):\ G\subseteq\mathcal O_{valid}(\mathcal S),\ \lvert G\rvert\ge k_\rho\right]
\tag{12.2}
```

$G$ is one complete set of independent origins, $\mathcal O_{valid}$ the origins that are not withdrawn and $k_\rho$ the number required. Parts of two different supports may not be combined. That is the same mistake as mixing the cost of one path with the mass of another in chapter 08.

Status of the table and (12.2): Proposed here. No code in this repository implements them.

**A first contact point that works today.** Take `A3Reader.read(text).to_dict()` or the record of `NT3Reader.read`. Store the events together with `checkpoint_sha256`, the source of the text and its version. Rebuild a decision with `replay` whenever a stored fact is withdrawn.

## Where to look

| Concept | file:function | Check | Status |
| --- | --- | --- | --- |
| Cubic step | [core/physics_core.py:PhysicsNativeSubstrate._bulk_boundary_deficit](../../src/ergt/core/physics_core.py#L315) | Read the line | Demonstrated from the code |
| Frontier closure | [optimized/frontier.py:frontier_geodesic_closure](../../src/ergt/optimized/frontier.py#L49) | `python -m unittest tests.test_handbook_formulas.Geometry.test_closure_is_two_searches_on_token_world_nodes` | Demonstrated, equal results |
| Profiles with fallback | [profiles.py:read](../../src/ergt/profiles.py#L151) | `python -m unittest tests.test_profiles` | Demonstrated, failure handling |
| Regions | [experiments/persistent_geometry/modules/regions.py:Store.revise](../../experiments/persistent_geometry/modules/regions.py#L66) | `python tests/check_variants.py --checkpoint CKPT --part persistent` | Experimental |
| Ledger (12.1) | [experiments/persistent_geometry/modules/field_memory.py:ScopedLedger.estimate](../../experiments/persistent_geometry/modules/field_memory.py#L178) | `python -m unittest tests.test_handbook_formulas.Persistence.test_ledger_mean_and_withdrawal` | Experimental, formula tested |
| Reading record | [a3/reader.py:A3Reader.describe](../../src/ergt/a3/reader.py#L102), [nt3/reader.py:NT3Reader.read](../../src/ergt/nt3/reader.py#L75) | See `docs/INTEGRATION.md` | Implemented, needs weights |
| Persistent graph, origins, withdrawal (12.2) | None | None | Proposed |
