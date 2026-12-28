# ERGT foundations

This handbook explains the mathematics of ERGT from zero and says where each formula lives in the code. It follows commit `09379dc` of this repository. When a natural formula and the code differ, the handbook states what the code does.

It uses three rules.

1. Every numbered formula is in [EQUATIONS.md](EQUATIONS.md), with a function, a line and a check.
2. The formulas marked "tested" there are written a second time in `tests/test_handbook_formulas.py`, in plain loops, and compared with the repository functions.
3. Result numbers appear only with a link to their file.

## Reading path

| Chapter | Question |
| --- | --- |
| [01](01-relation-and-example.md) | What is a relation, and what does an answer consist of? |
| [02](02-identity-and-field.md) | What does the model know about one token? |
| [03](03-pair-measurements.md) | What is measured between two tokens? |
| [04](04-connection-laws.md) | How do measurements become eight connection strengths? |
| [05](05-edge-geometry.md) | How does strength become length, and which links may be used? |
| [06](06-events.md) | How is a fact proposed from the text? |
| [07](07-closure.md) | When are the two ends of a fact connected? |
| [08](08-decision.md) | Why can a cheap path be impossible? |
| [09](09-training.md) | What is learned, and from which labels? |
| [10](10-tracing.md) | What would have changed the answer? |
| [11](11-text-reader.md) | How does the same geometry read sentences? |
| [12](12-cost-and-handover.md) | What does it cost, and what must a memory add? |

A programmer who wants only the decision can read 01, 08 and 10. A reader interested in geometry needs 02 to 07.

## Status labels

| Label | Meaning |
| --- | --- |
| Demonstrated | Checked within the stated scope: a formula equals the code in the numeric test, or a result has a linked record |
| Experimental | Code exists and runs, but it is a pilot or not equivalent to the reference |
| Proposed | A design. No code here |
| Open | A question without an answer yet |

"Demonstrated" never extends beyond the scope next to it. A formula that equals the code says nothing about accuracy.

## Notation

| Symbol | Meaning | Name in code |
| --- | --- | --- |
| $i, j$ | Token positions, from 0 | `source`, `target` indices |
| $n$ | Number of valid tokens in one input | `valid_token_mask.sum()` |
| $w$ | World, 0 to 7 | `WORLD_NAMES` |
| $k$ | Field step, 0 to 2 | `field_steps` |
| $\psi_i$ | Field state of token $i$, width $d$ (48 on A3) | `psi` |
| $u_i$ | Identity code of token $i$, 64 numbers | `identity` |
| $\sigma(x)$ | $1/(1+e^{-x})$ | `torch.sigmoid` |
| $\hat z$ | $z/\max(\lVert z\rVert,\epsilon)$ | `F.normalize` |
| $\epsilon$ | $10^{-6}$ | `eps` |
| $\Phi_{ij}$ | Adhesion | `phi` |
| $E_{wij}$ | Edge weight with memory | `world_edge_weight` |
| $\ell_{wij}$ | Length | `world_edge_length` |
| $S_{wij}$ | Action of a link | `world_action` |
| $e$ | Event: one proposed fact | event slot |
| $a_e, \tau_e, D_e, \zeta_e$ | Cost, transmission, deficit, terminal factor | `event_hard_action`, `event_measured_*` |
| $r$ | Register, 0, 1 or 2 | `register` |
| $C(c)$ | Least cost of a valid path to candidate $c$ | `candidate_valid_action` |

`S` with one pair index, $s_{ij}$, is pair stability. `S` with a world, $S_{wij}$, is the action. The code spells them `stability` and `world_action`.

## Checks

From the repository root:

```bash
python -m unittest tests.test_handbook_formulas     # formulas against the code
python docs/handbook/check_links.py                 # every address in this handbook
python -m unittest discover -s tests                # everything
```

No check needs trained weights. Weights are not in the repository.

A scientific article on ERGT is under review elsewhere. This handbook was written from the code.
