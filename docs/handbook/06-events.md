# 06. How is a fact proposed from the text?

An *event* is one proposed fact. It is anchored at the relation word.

## Relation and presence

A linear head reads the first field state of every token and gives four probabilities: none, `raises`, `shifts`, `keeps`.

```math
p_{i\lambda}=\mathrm{softmax}_\lambda\left(H\,\hat\psi_i^{(0)}+h\right),\qquad \mathrm{presence}_i=\sum_{\lambda\ge1}p_{i\lambda}
\tag{6.1}
```

Tokens are ranked, those with a relation as top class first, and at most $\max(8,2P)$ slots are kept, where $P$ is the number of tokens with presence at least 0.45. The cap is 80. Inputs of 64 tokens or fewer keep every token as a slot.

## Endpoints

The source is the token at $-1$ and the target the token at $+1$. Each is then mapped to the *first occurrence* of the same string:

```math
\mathrm{src}(i)=\min\{m:u_m=u_{i-1}\},\qquad \mathrm{dst}(i)=\min\{m:u_m=u_{i+1}\}
\tag{6.2}
```

In the example the anchor is token 59, `shifts`. Its neighbours are at 58 and 60. Their first occurrences are 18 and 10 in the header. So every fact about `node_320` meets at position 18, and facts can be chained.

This is a fixed rule. The code also computes learned endpoint scores, but a mask allows only the position in (6.2). If the neighbour is not the real endpoint, the event is wrong and the geometry cannot repair it. The question's source and candidates are bound the same way, to the token right of a marker that the model has to recognise.

## Costs

A window of seven tokens, the anchor and the six to its right, gives five numbers:

```math
\tilde a=0.1+\mathrm{softplus}(\cdot),\quad \tilde\tau=\sigma(\cdot),\quad \tilde D=\mathrm{softplus}(\cdot),\quad \tilde\zeta=\sigma(\cdot),\quad \mathrm{open}=\sigma(\cdot)
\tag{6.3}
```

They are rounded before use:

```math
a^\circ=\max\left(0.5,\ 0.5\,\mathrm{round}(\tilde a/0.5)\right),\quad
\tau=\begin{cases}1&\tilde\tau\ge0.5\\0.25&\text{else}\end{cases},\quad
D=\begin{cases}0&\tilde D\le1\\2&\text{else}\end{cases},\quad
\zeta=\begin{cases}1&\tilde\zeta\ge0.5\\0.25&\text{else}\end{cases}
\tag{6.4}
```

In the saved reading, one event has unrounded cost 11.0194 and rounded cost 11. Ties of `round` go to the even neighbour.

## A proposal bends the geometry

Selected events add weight between their endpoint positions, before the mesh is placed. With learned endpoint distributions $p^{src},p^{dst}$ and slots $e$:

```math
q_{ij}=\sum_{\lambda\ge1}\min\left(1,\sum_e p^{src}_{ei}\,p_{e\lambda}\,p^{dst}_{ej}\right),\qquad \bar q_{ij}=\frac{q_{ij}}{\max(\max q,\epsilon)}
\tag{6.5}
```

```math
E'_{wij}=1-(1-E_{wij})(1-\kappa\,\bar q_{ij}),\qquad \kappa=\sigma(g_\kappa),\quad w\in\{1,2,4,5\}
\tag{6.6}
```

A proposal closes the fraction $\kappa\bar q$ of the gap to 1. At the start $\kappa=0.818$, so a full proposal lifts 0.303 to 0.873. Without a proposal nothing changes. This feedback is not evidence: a wrong proposal lifts its own link too.

The endpoint distributions in (6.5) are the learned scores of the field inducer, before the exact rule (6.2) replaces them.

## Where to look

| Concept | file:function | Check | Status |
| --- | --- | --- | --- |
| Relation head (6.1) | [core/physics_core.py:RolePreservingGeometricFieldInducer.forward](../../src/ergt/core/physics_core.py#L870) | Read the line | Implemented, not tested here |
| Slot count | [core/native_solver.py:ProductManifoldFieldInducer._event_slot_count](../../src/ergt/core/native_solver.py#L393) | Read the function | Implemented, not tested here |
| Endpoints (6.2) | [core/native_solver.py:IdentityFibreMetricBinder.forward](../../src/ergt/core/native_solver.py#L523) | `python -m unittest tests.test_handbook_formulas.Geometry.test_endpoints_are_first_mentions_of_the_neighbours` | Demonstrated, one input, untrained |
| Cost window (6.3) | [core/native_solver.py:LocalPhysicalConditionField.forward](../../src/ergt/core/native_solver.py#L700) | Read the function | Implemented, not tested here |
| Rounding (6.4) | [core/native_solver.py:registered_hard_measurements](../../src/ergt/core/native_solver.py#L622) | `python -m unittest tests.test_handbook_formulas.Decision.test_rounding_absorbs_the_geometric_correction` | Demonstrated, formula |
| Feedback (6.5), (6.6) | [core/physics_core.py:RolePreservingGeometricFieldInducer.forward](../../src/ergt/core/physics_core.py#L1016) | `python -m unittest tests.test_handbook_formulas.Geometry.test_event_feedback_and_mesh_floor` | Demonstrated, formula (6.6) |
