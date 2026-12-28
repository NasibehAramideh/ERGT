# 07. When are the two ends of a fact connected?

Positions 18 and 10 need not share a direct link. The closure asks whether any chain of admitted links joins them.

## The search space

A node is a pair: position $i$ in world $w$. From a node one can

- follow a link inside the world. Allowed are the 16 cheapest of the links that passed top-16 and the cone, plus the mesh links inside the cone;
- stay at $i$ and change to another relation world, at cost $0.15$.

## Two searches

Least total action, starting at 0 in every relation world at the source:

```math
H(w',j)=\min\left(H(w',j),\ \min_{i}\left\{H(w',i)+S_{w'ij}\right\},\ \min_{w\neq w'}\left\{H(w,j)+0.15\right\}\right)
\tag{7.1}
```

Widest path, the strongest weakest link, starting at the routing share $\alpha_w$:

```math
U(w',j)=\max\left(U(w',j),\ \max_i\min\{U(w',i),\tilde E_{w'ij}\},\ \max_{w\ne w'}\min\{U(w,j),e^{-0.15}\}\right)
\tag{7.2}
```

At the target, $H_e=\min_wH(w,\mathrm{dst})$ and $U_e=\max_wU(w,\mathrm{dst})$. The gate of the event is $U_e$ if $H_e$ is finite, else 0. At most $\max(12,40)=40$ steps run, and they stop when nothing improves. One step relaxes all links once and then all world changes.

Two searches answer two questions. $H$ grows with path length. $U$ does not, so a long chain of solid links keeps a high score.

## Example

From 18 to 10 the gap is $-8$, one mesh link. From 9 to 64 the gap is 55, and halving steps give $9\to41\to57\to61\to63\to64$. Any gap up to 767 needs at most 9 such links.

## What this gate can and cannot reject

Combine three facts. Mesh links always pass the cone (chapter 05). Any two positions are joined by at most 9 of them. The budget is 40 steps. So:

> With default settings, valid tokens without gaps and at least one active relation world, every event is connected. The gate then rejects nothing.

The mesh therefore *guarantees access*. It does not test truth. What removes a false fact is the presence threshold, the relation class and the predicted open flag. A wrong event with good scores gets through.

The gate matters when the mesh is removed.

**Demonstrated, on A3 development data, four trained ERGT readers.** With the mesh 509 of 512 supported 32-step problems were solved. Without mesh links and floor it was 78. Forcing the gate open without the mesh gave 509 again ([table](https://github.com/jalaljafari2009/ERGT-R1/blob/da7d93f3bb93b9b4c30e872642e183e3ce4dbcfd/evidence/E9_reachability_gate.csv), [method](https://github.com/jalaljafari2009/ERGT-R1/blob/da7d93f3bb93b9b4c30e872642e183e3ce4dbcfd/evidence/E9_decision_path.md)). So those failures were lost connections, not misread facts.

## From action to event cost

The closure's action also corrects the event cost. With $\bar H$ the presence-weighted mean of $H$ over connected events:

```math
h_e=0.15\tanh(H_e-\bar H),\qquad a_e=\max\left(0.5,\ 0.5\,\mathrm{round}\left(\frac{a^\circ_e+h_e}{0.5}\right)\right)=a^\circ_e
\tag{7.3}
```

The correction stays below 0.15, and the distance to the next rounding boundary is 0.25. Rounding removes it. So geometry never changes a decided cost. The test checks the identity, and 112,341 recorded events agree ([counts](https://github.com/jalaljafari2009/ERGT-R1/blob/da7d93f3bb93b9b4c30e872642e183e3ce4dbcfd/evidence/E9_action_resolution.csv)).

## Admission

```math
\mathrm{admit}_e=[\mathrm{presence}_e\ge0.45]\cdot[\lambda_e\neq\text{none}]\cdot[\mathrm{gate}_e>0]\cdot[\mathrm{open}_e\ge0.5]\cdot[\text{all roles available}]
\tag{7.4}
```

$\lambda_e$ is the top class among none, with probability $1-\mathrm{presence}_e$, and the three relations.

## Where to look

| Concept | file:function | Check | Status |
| --- | --- | --- | --- |
| Links used | [core/product_geodesic.py:_sparse_product_edges](../../src/ergt/core/product_geodesic.py#L59) | `python -m unittest tests.test_handbook_formulas.Geometry.test_closure_is_two_searches_on_token_world_nodes` | Demonstrated, formula |
| Two searches (7.1), (7.2) | [core/product_geodesic.py:product_manifold_geodesic_closure](../../src/ergt/core/product_geodesic.py#L174) | Same test | Demonstrated, formula |
| Gate always open with the mesh | [core/native_solver.py:_product_manifold_event_values](../../src/ergt/core/native_solver.py#L750) | `python -m unittest tests.test_handbook_formulas.Geometry.test_mesh_opens_every_connectivity_gate` | Demonstrated, default settings |
| Correction (7.3) | [core/native_solver.py:gauge_fixed_world_action](../../src/ergt/core/native_solver.py#L936) | `python -m unittest tests.test_handbook_formulas.Decision.test_rounding_absorbs_the_geometric_correction` | Demonstrated, rounding part |
| Admission (7.4) | [a3/a3_decision_rules.py:predicted_graph](../../src/ergt/a3/a3_decision_rules.py#L28) | Read the function | Implemented, not tested here |
| Long chain, broken cone | [core/product_geodesic.py:analytic_product_manifold_oracle_audit](../../src/ergt/core/product_geodesic.py#L403) | Call it, read `contract_pass` | Demonstrated, constructed case |
