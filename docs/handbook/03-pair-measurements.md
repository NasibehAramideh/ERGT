# 03. What is measured between two tokens?

Take an ordered pair, source $i$ and target $j$. In the example, `node_320` at position 18 and `node_173` at position 10. The model computes twelve numbers for it. Six use learned maps, the others only positions, codes and state sizes.

| Symbol | Name in code | Asks |
| --- | --- | --- |
| $C_{ij}$ | `coherence` | Do two learned projections agree? |
| $R_{ij}$ | `reconstruction` | Does a second projection pair agree? |
| $I_{ij}$ | `identity_overlap` | Is it the same symbol? |
| $L_{ij}$ | `locality` | Is it near? |
| $W_{ij}$ | `bridge` | Is it far? |
| $s_{ij}$ | `stability` | Are both ends stable? |
| $\lvert\Delta\rho\rvert_{ij}$ | `density_delta` | Do the state sizes differ? |
| $G_{ij}$ | `gradient_fit` | Are the state sizes alike? |
| $F_{ij}$ | `density_flow` | Is the source denser? |
| $O_{ij}$ | `order` | Are both ends selective? |
| $N_{ij}$ | `novelty` | Is the target unlike everything? |
| $B_{ij}$ | `boundary_reconstructibility` | Were both ends rebuilt well? |

## Formulas

Different maps serve the two ends, so $C_{ij}\neq C_{ji}$ is allowed:

```math
C_{ij}=\left[\tfrac12\left(1+\langle\widehat{A\psi_i},\widehat{A'\psi_j}\rangle\right)\right]_{\epsilon}^{1},\qquad
R_{ij}=\sigma\left(2\langle\widehat{Q\psi_i},\widehat{Q'\psi_j}\rangle\right)
\tag{3.1}
```

$R$ therefore stays in $[0.119,\,0.881]$.

```math
I_{ij}=e^{-2\lVert u_i-u_j\rVert^2}=e^{-\mathrm{Ham}(i,j)/8},\quad
L_{ij}=e^{-\lvert i-j\rvert/5},\quad
W_{ij}=1-e^{-\lvert i-j\rvert/18}
\tag{3.2}
```

For the pair above $I=e^{-30/8}\approx0.024$. For two mentions of one name $I=1$.

```math
s_i=\sigma(q^\top\psi_i+q_0),\quad s_{ij}=\sqrt{s_is_j},\qquad
\rho_i=\frac{\mathrm{mean}(\psi_i^2)}{\max(\max_m\mathrm{mean}(\psi_m^2),\epsilon)}
\tag{3.3}
```

```math
\lvert\Delta\rho\rvert_{ij}=\lvert\rho_i-\rho_j\rvert,\quad
G_{ij}=e^{-\lvert\rho_i-\rho_j\rvert},\quad
F_{ij}=\sigma\left(4(\rho_i-\rho_j)\right)
\tag{3.4}
```

Order and novelty look at a whole row of coherences. Let $p_{ij}$ be the softmax of $C_{ij}$ over valid $j\neq i$, and $m=n-1$ the number of those targets:

```math
O_i=\left[1+\frac{\sum_{j\ne i}p_{ij}\log p_{ij}}{\log m}\right]_\epsilon^1,\quad O_{ij}=\sqrt{O_iO_j},\qquad
N_{ij}=\left[1-\max_{m\neq j}C_{jm}\right]_\epsilon^1
\tag{3.5}
```

$N_{ij}$ does not depend on the source. It is the novelty of the target.

```math
B_{ij}=e^{-(\delta_i+\delta_j)/2}
\tag{3.6}
```

$\delta$ comes from the previous step, equation (2.5). In the first step $B=1$.

## Two consequences worth knowing

**Order is always small.** The softmax inputs lie in $[0,1]$, so no row can be very selective. The largest possible $O_i$ is about 0.05 for 10 targets, 0.03 for 100 and 0.02 for 700. This follows from the formula alone, whatever the weights are.

**Nothing here is a probability.** The values are bounded scores. A large $C$ is not evidence that the text states a fact.

## Where to look

| Concept | file:function | Check | Status |
| --- | --- | --- | --- |
| (3.1) to (3.6) | [core/physics_core.py:PhysicsNativeSubstrate._pair_observables](../../src/ergt/core/physics_core.py#L169) | `python -m unittest tests.test_handbook_formulas.Measurements.test_pair_measurements_laws_and_gate` | Demonstrated, formula |
| Row entropy | [core/physics_core.py:_normalized_entropy](../../src/ergt/core/physics_core.py#L113) | Same test | Demonstrated, formula |
| Bound on order | [core/physics_core.py:PhysicsNativeSubstrate._pair_observables](../../src/ergt/core/physics_core.py#L228) | `python -m unittest tests.test_handbook_formulas.Measurements.test_order_is_small_by_construction` | Demonstrated, all weights |
