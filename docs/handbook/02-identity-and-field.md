# 02. What does the model know about one token?

Two different things: which symbol it is, and what it means here.

## Identity: is this the same symbol?

Each token string becomes a signed 64-bit BLAKE2b number. Its bits give a code of length one:

```math
u_{i,b}=\frac{2\,\mathrm{bit}_b(i)-1}{\sqrt{64}},\qquad
\lVert u_i-u_j\rVert^2=\frac{\mathrm{Ham}(i,j)}{16}
\tag{2.1}
```

$\mathrm{Ham}$ counts differing bits. Equal strings have distance 0. For `node_320` and `node_173`, 30 bits differ, so the squared distance is 1.875. The code is fixed. Training cannot make two names look alike in this channel.

The name is also the limit. The same string means the same symbol inside one input, and nothing more. Two inputs can use `node_7` for different things.

## Meaning: a separate vocabulary id

The same number selects an embedding row. A string seen in training has its own row. Any other string falls into one of 128 shared hash buckets on A3. Two unknown names may share a bucket and still differ in identity.

## The field state

```math
\psi_i^{(0)}=f_\psi\left(\mathrm{emb}_i+\mathrm{pos}_i+\gamma\,f_{id}(u_i)\right),\qquad
\gamma=0.75+0.5\,\sigma(g)
\tag{2.2}
```

$f_\psi$ is LayerNorm, linear, SiLU, linear. $f_{id}$ is LayerNorm and a linear map without bias. $\mathrm{pos}$ is the usual sinusoid. The gain $\gamma$ stays between 0.75 and 1.25, so the identity term cannot be switched off.

Three steps then update the state. With $T_{wij}$ the transport weights and $V_w$ one linear map per world:

```math
M_i=\frac{1}{\lvert\mathcal W\rvert}\sum_{w\in\mathcal W}\sum_j T_{wij}V_w(\psi_j)
\tag{2.3}
```

```math
\pi_i\leftarrow 0.55\,\pi_i+0.45\,f_{upd}(\psi_i,M_i),\qquad \psi_i\leftarrow \mathrm{LayerNorm}(\psi_i+\pi_i)
\tag{2.4}
```

$\pi$ starts at zero. $\mathcal W$ is the set of active worlds, all eight unless an intervention removes one.

## Two configurations, one line of difference

| Name | Stored name | $T_{wij}$ |
| --- | --- | --- |
| ERGT | `kernel_identity` | 1 if $i=j$, else 0 |
| ERGT + neighbour transport | `ergt` | Softmax over admissible links, equation (5.6) |

In ERGT the inner sum is $V_w(\psi_i)$. So each final state depends only on that token's own word, code and position. Changing any edge weight leaves $\psi$ unchanged. The test confirms this bit for bit on an untrained model. Tokens still meet, but later: in pair measurements, in the seven-token window of chapter 06, and in the question readout.

A copy of the first state, $\hat\psi^{(0)}$, is kept as `typed_payload_charge`. The relation word is read from it, so later steps cannot turn `raises` into `shifts`.

## Reconstruction deficit

After each step a decoder $h$ tries to rebuild the new state from one and two transport steps, with the same $T$. With $\bar T=\frac18\sum_w T_w$ and mean squares over the $d$ features:

```math
\delta_i=\tfrac12\left(\mathrm{mse}\left(h((\bar T\psi)_i),\psi_i\right)+\mathrm{mse}\left(h((\bar T^2\psi)_i),\psi_i\right)\right)
\tag{2.5}
```

The first step uses $\delta=0$. In ERGT $\bar T$ is the identity, so $\delta$ is the plain decoder error of the token itself, and both terms are equal.

## Where to look

| Concept | file:function | Check | Status |
| --- | --- | --- | --- |
| 64-bit id | [core/matched_data.py:raw_token_fingerprint_id](../../src/ergt/core/matched_data.py#L52) | `python -m unittest tests.test_handbook_formulas.Measurements.test_identity_distance_is_hamming_distance` | Demonstrated, formula |
| Code and vocabulary id (2.1) | [core/native_solver.py:RawTokenInputAdapter.forward](../../src/ergt/core/native_solver.py#L109) | `python -m unittest tests.test_handbook_formulas.Measurements.test_identity_distance_is_hamming_distance` | Demonstrated, formula |
| Initial state (2.2) | [core/physics_core.py:PhysicsNativeSubstrate.forward](../../src/ergt/core/physics_core.py#L518) | Read the line | Implemented, not tested here |
| Update (2.3), (2.4) | [core/physics_core.py:PhysicsNativeSubstrate.forward](../../src/ergt/core/physics_core.py#L605) | `python -m unittest tests.test_handbook_formulas.Measurements.test_memory_length_cone_admission_action_transport_update` | Demonstrated, formula |
| Deficit (2.5) | [core/physics_core.py:PhysicsNativeSubstrate._bulk_boundary_deficit](../../src/ergt/core/physics_core.py#L307) | Same test | Demonstrated, formula |
| Two configurations | [a3/kernels.py:KernelSwapSubstrate._mixing_kernel](../../src/ergt/a3/kernels.py#L78) | `python -m unittest tests.test_handbook_formulas.Geometry.test_local_field_does_not_see_the_edges` | Demonstrated, untrained model |
