# Architecture

Shapes use `B` batch, `T` tokens, `H` hidden width (48 on A3, 96 in the final NT3 runs), `W = 8` worlds and `E` event slots. File names are under `src/ergt/`.

## Overview

```mermaid
flowchart LR
    X[Token ids and mask] --> P[Field state psi]
    X --> I[64-bit token identity]
    P --> O[Pair measurements]
    I --> O
    O --> L[Eight connection laws and Phi gate]
    L --> G[Edge weights, sparsity, length, cone]
    G -->|three field steps| P
    G --> C[Multi-step closure]
    P --> E[Event fields]
    I --> E
    C --> A[Admission of events]
    E --> A
    A --> S[Exact solver]
    S --> D[Answer or abstain]
```

## 1. Input

Each whitespace token becomes a signed 64-bit BLAKE2b hash. `RawTokenInputAdapter` (`core/native_solver.py`) derives two things from it: a vocabulary id for meaning, and a 64-value identity vector that only says whether two tokens are the same symbol. Unknown tokens fall into 128 hash buckets.

The model call is `model(raw_token_ids=[B, T] int64, valid_token_mask=[B, T] bool)`. It receives no label and no parsed graph.

## 2. Geometry (`core/physics_core.py`)

For three field steps:

1. **Measure pairs.** For each ordered pair of tokens: coherence, reconstruction, identity overlap, locality, stability, density change and flow, novelty, order, and how well one side can be rebuilt from the boundary.
2. **Apply eight laws.** Each world combines some of these measurements into a connection strength `[B, W, T, T]`: `causal_flow`, `semantic_manifold`, `predictive_reconstruction`, `memory_curvature`, `long_bridge`, `contrast_boundary`, `novelty_surprise`, `density_source_sink`. The Phi gate, a geometric mean of six measurements, scales all of them.
3. **Form the graph.** Edge weights keep a memory across steps. The strongest 16 links per token are kept. Length is `-log(weight)`. A link is admissible if its length fits the cone budget of the source token.
4. **Update the field.** In ERGT each token uses its own projected value. In ERGT + neighbour transport, values also move along admissible links with weights `softmax(-action / temperature)`.

Coherence is a normalised similarity between two learned projections. It is one measurement among several, and no state is averaged with it. The question readout does use a learned weighted average over tokens to find the question's roles.

## 3. Events (`core/native_solver.py`)

A token that states a relation is an event anchor. For each selected anchor the model gives a relation, an action cost, a transmission, a deficit, a terminal value and a cone flag. The source and target are the tokens next to the anchor, mapped to the first occurrence of the same symbol.

Continuous costs are rounded before they are used: action to a grid of 0.5, transmission and terminal value to 1.0 or 0.25, deficit to 0 or 2. The geometric correction to an action is smaller than half a grid step, so it cannot move a cost to another grid point.

## 4. Admission

An event reaches the solver only if its presence is at least 0.45, a relation is chosen, its cone flag is open, and its two endpoints are connected in the closed graph. The closure (`core/product_geodesic.py`) is a Bellman relaxation over token and world states for up to 40 steps. A fixed dyadic mesh links positions at power-of-two distances and gives those links a minimum weight. With default settings this mesh joins every pair of valid tokens, so the connection test guarantees access and rejects nothing.

Two different things follow, and they should not be mixed up. In ERGT on A3, the mesh and the closure are needed to admit events in long problems, while randomising the learned weights with the mesh in place leaves the tested decisions unchanged. On NT3 the relation reader takes the edge weights as input features, so there the weights are read directly.

`src/ergt/optimized/frontier.py` is a drop-in form of the closure. It relaxes only links whose source changed in the previous step and returns the same values. Choose it by name with `ergt.profiles`, which also records whether it ran ([PROFILES.md](PROFILES.md)).

## 5. Solver

```mermaid
flowchart LR
    F[Admitted facts] --> K[State: node, register, deficit, payload]
    K -->|follow one fact, keep least action| K
    K --> V{Candidate valid?}
    V -->|register matches, payload at least 0.5, deficit at most 1| Q[Compare least actions]
    V -->|neither candidate| N[Abstain]
    Q -->|difference below 0.2| N
    Q -->|otherwise| Y[Cheaper candidate]
```

There are two rules:

- **Path-consistent** (`a3/constrained_replica.py`) keeps every constraint on one and the same path. The reader uses this rule.
- **Original** (`hard_min_plus_typed_boundary_solve`) minimises each quantity separately, so it can combine values from different paths. It is kept for comparison.

`a3/reference_solver.py` is a separately written solver that lists walks explicitly.

## NT3

`nt3/model.py` places a relation reader on the same geometric substrate. Each token can act as an anchor and points to the two people it relates, using their states, their distance and the edge weights between them. A typed closure (`nt3/kinship.py`) composes the relations and returns an answer, or abstains when there is no path or the cheapest derivations disagree.
