# 04. How do measurements become connection strengths?

## Adhesion: one gate for every link

```math
\Phi_{ij}=\exp\left(\frac16\sum_{x\in\{C,R,s,G,O,B\}}\log\max(x_{ij},\epsilon)\right)
\tag{4.1}
```

This is a geometric mean. One poor factor lowers the gate but rarely closes it. Dividing one factor by 10 divides $\Phi$ by $10^{1/6}\approx1.47$.

Illustrative values for the example pair: $C=0.9$, $R=0.8$, $s=0.9$, $G=0.95$, $O=0.01$, $B=0.9$. Then $\Phi=0.421$. The other five factors alone would give 0.889. Because $O$ is always small, it lowers every link of an input. What separates links is mostly the rest.

## Eight laws, eight views

Each law, called a *world*, combines a few measurements into a score $Z_{wij}$:

| $w$ | Name | $Z_{wij}$ | High when |
| --- | --- | --- | --- |
| 0 | `causal_flow` | $L\,G\,s$ | Near, similar size, stable |
| 1 | `semantic_manifold` | $\max(\sqrt{C\,I},\epsilon)\,O$ | Coherent and same symbol |
| 2 | `predictive_reconstruction` | $R\,B$ | Projections agree, both ends rebuilt |
| 3 | `memory_curvature` | $s\,I\,(1+L)/2$ | Stable repeat of a symbol |
| 4 | `long_bridge` | $W\,\max(C,I)\,R$ | Far but related |
| 5 | `contrast_boundary` | $\lvert\Delta\rho\rvert\,s$ | Sizes differ |
| 6 | `novelty_surprise` | $N\,(1+W)/2$ | Unusual target |
| 7 | `density_source_sink` | $F\,(1+C)/2$ | Flow from dense to thin |

Each world learns a scale $\xi_w$ and an offset $b_w$, both 0 at the start:

```math
Y_{wij}=\Phi_{ij}\;\sigma\left(e^{\xi_w}\,\mathrm{logit}\left([Z_{wij}]_{10^{-5}}^{1-10^{-5}}\right)+b_w\right)
\tag{4.2}
```

With $\xi=b=0$ this is $\Phi Z$. In the example $Z_2=0.8\times0.9=0.72$ and $Y_2=0.303$. Since the scale $e^{\xi_w}$ is positive, training can bend a law but cannot reverse its order.

## What each world is allowed to do

Roles read fixed subsets of worlds:

| Role | Worlds |
| --- | --- |
| entity | 3, 7 |
| relation | 1, 2, 4, 5 |
| pointer | 0, 3, 4, 7 |
| question | 1, 5, 6, 7 |
| boundary | 5, 6, 7 |

A learned softmax $\alpha$ chooses inside a subset, from the average state of the input. Only the relation worlds 1, 2, 4 and 5 can connect the ends of an event in chapter 07.

The names are labels for formulas. "Causal" does not mean that the model has found a cause, and "curvature" does not mean that world 3 computes one. A separate curvature observer exists and has no effect on the answer.

**Are eight laws the right ones?** Open. Variants with one or two learned laws were trained on A3 and solved 512 of 512 supported short problems and 922 to 1,013 of 1,024 long ones ([records](https://github.com/jalaljafari2009/ERGT-R1/blob/da7d93f3bb93b9b4c30e872642e183e3ce4dbcfd/evidence/E2_A3.csv), rows `world_*`, development data). So the task does not require these eight. The variants are in `experiments/world_designs` and are Experimental.

## Where to look

| Concept | file:function | Check | Status |
| --- | --- | --- | --- |
| Adhesion (4.1) | [core/physics_core.py:PhysicsNativeSubstrate._phi_gate](../../src/ergt/core/physics_core.py#L283) | `python -m unittest tests.test_handbook_formulas.Measurements.test_pair_measurements_laws_and_gate` | Demonstrated, formula |
| Laws (4.2) | [core/physics_core.py:PhysicsNativeSubstrate._world_potentials](../../src/ergt/core/physics_core.py#L258) | Same test | Demonstrated, formula |
| Worked numbers | [core/physics_core.py:PhysicsNativeSubstrate._phi_gate](../../src/ergt/core/physics_core.py#L283) | `python -m unittest tests.test_handbook_formulas.Measurements.test_worked_numbers` | Demonstrated, illustrative input |
| Role routing | [core/physics_core.py:RolePreservingGeometricFieldInducer._role_states](../../src/ergt/core/physics_core.py#L744) | Read the function | Implemented, not tested here |
| Curvature observer | [core/physics_core.py:PhysicsNativeSubstrate.curvature_observer](../../src/ergt/core/physics_core.py#L413) | Runs under `torch.no_grad` | Implemented, no effect on answers |
| Other law sets | [experiments/world_designs/world_designs.py:build_world_model](../../experiments/world_designs/world_designs.py#L144) | Needs training | Experimental |
