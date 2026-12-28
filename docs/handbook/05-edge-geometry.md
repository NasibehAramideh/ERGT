# 05. How does strength become length?

## Edge memory inside one input

The three field steps give three estimates of each strength. They are smoothed:

```math
E^{(0)}=Y^{(0)},\qquad E^{(k)}=0.45\,E^{(k-1)}+0.55\,Y^{(k)}\quad(k=1,2),\qquad E_{wii}=0
\tag{5.1}
```

This memory starts empty for every input and is gone after it. Nothing here survives to the next text. That is the main reason why a brain needs another store.

## Length

```math
\ell_{wij}=-\log\max(E_{wij},\epsilon),\qquad \ell_{wii}=30
\tag{5.2}
```

Adding lengths multiplies strengths. Two links of 0.9 and 0.8 have length 0.329 together. One link of 0.6 has length 0.511. The two-step route is shorter. $\ell_{ij}$ and $\ell_{ji}$ may differ, and the triangle inequality may fail, so this is a cost and not a metric in the strict sense.

## Which links may be used?

Each token has a speed $v_i$, and far targets get a larger budget:

```math
v_i=1.25+2\,\sigma(c^\top\psi_i+c_0),\qquad
\mathrm{budget}_{ij}=v_i\left(1+\frac{\lvert i-j\rvert}{\max(1,n-1)}\right)
\tag{5.3}
```

```math
\mathcal A_{wij}=\mathbf 1[j\in\mathrm{Top16}_{wi}]\cdot\mathbf 1[\ell_{wij}\le\mathrm{budget}_{ij}]\cdot\mathbf 1[i\ne j]
\tag{5.4}
```

The second factor is called the *cone*. The budget lies between 1.25 and 6.5. So a link of weight 0.287 or more always passes, since $e^{-1.25}=0.287$.

In the example $E_2=0.303$ gives $\ell=1.194$. With an illustrative speed 2 the budget over 8 positions among 123 tokens is $2(1+8/122)=2.131$. The link is inside the cone.

## Action

```math
S_{wij}=\ell_{wij}+0.75\,(1-B_{ij})+0.5\,(1-s_{ij})+8\cdot\mathbf 1[\ell_{wij}>\mathrm{budget}_{ij}]
\tag{5.5}
```

Example: $1.194+0.075+0.05=1.319$.

## Transport weights

Over admissible links and the token itself:

```math
T_{wij}=\frac{e^{-S_{wij}/0.72}}{\sum_{m\in\mathcal A_{wi}\cup\{i\}}e^{-S_{wim}/0.72}}
\tag{5.6}
```

The diagonal has length 30 and lies outside the cone, so its action is at least 38. With even one admissible neighbour, the token's own share is practically zero. Its state reaches the next step through $\psi_i$ in (2.4), not through $T$. With no admissible neighbour, $T_{ii}=1$.

ERGT computes (5.6) and then replaces it by the identity. The weights $E$ remain in use for admission and, in the text reader, as features.

## The mesh

For long inputs, links at offsets $\pm1,\pm2,\pm4,\dots,\pm512$ receive a minimum weight in the relation worlds, after the event feedback of chapter 06:

```math
\tilde E_{wij}=\max(E'_{wij},\,0.35)\quad\text{if }\lvert i-j\rvert=2^q,\ q\le 9,\ w\in\{1,2,4,5\};\qquad \tilde E_{wij}=E'_{wij}\ \text{otherwise}
\tag{5.7}
```

Lengths, cone and action are computed again from $\tilde E$. Since $-\log0.35=1.05<1.25$, **a mesh link always passes the cone**, whatever the weights are. Chapter 07 uses this fact.

## Where to look

| Concept | file:function | Check | Status |
| --- | --- | --- | --- |
| Memory, length, cone, action, transport (5.1) to (5.6) | [core/physics_core.py:PhysicsNativeSubstrate.forward](../../src/ergt/core/physics_core.py#L544) | `python -m unittest tests.test_handbook_formulas.Measurements.test_memory_length_cone_admission_action_transport_update` | Demonstrated, formula |
| Top-16 mask | [core/physics_core.py:PhysicsNativeSubstrate._sparse_mask](../../src/ergt/core/physics_core.py#L297) | Same test, with 4 links | Demonstrated, formula |
| Mesh offsets | [core/native_solver.py:valid_domain_multiscale_backbone_mask](../../src/ergt/core/native_solver.py#L225) | `python -m unittest tests.test_handbook_formulas.Geometry.test_event_feedback_and_mesh_floor` | Demonstrated, formula |
| Mesh floor (5.7) | [core/native_solver.py:padding_independent_multiscale_support](../../src/ergt/core/native_solver.py#L257) | Same test | Demonstrated, formula |
