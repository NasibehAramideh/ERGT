# 11. How does the same geometry read sentences?

NT3 reads English family stories.

```text
[Ava] took her brother [Ben] to school. [Ben] visited his daughter [Cleo].
```

Names are marked and genders are given. A fact $(a,r,b)$ means "$b$ is the $r$ of $a$". There are 20 words such as `son` or `aunt`, and a class for "no relation".

## What stays and what changes

| Part | A3 | NT3 |
| --- | --- | --- |
| Field, measurements, laws, edges (02 to 05) | Used | Same code, width 96 in the reported runs |
| Token meaning | Trained embedding | Frozen 100-number word vector, projected, plus a learned correction |
| Fact reader | Neighbours of the relation word | Pointers to mentions |
| Mesh, closure, admission (07) | Used | Not used |
| Edge weights in the readout | Only through admission | Direct input features |
| Solver | Register, costs, resources | Relation words, number of facts |

## Finding who is related to whom

Each token $i$ can state $k=0,1$ relations. The state is first mixed with the three neighbours on each side. A pointer scores every mention $m$ from both states, their product, a distance bucket and the eight edge weights in both directions. Softmax runs over mentions, and mentions of one person are added:

```math
p^{src}_{ik}(a)=\sum_{m\in\mathrm{mentions}(a)}\mathrm{softmax}_m\left(g^{src}_k(i,m)\right),\qquad p^{dst}\text{ likewise}
\tag{11.1}
```

With $z_{ikr}$ the score of word $r$ at slot $(i,k)$:

```math
s_{ab}(r)=\max_{i,k}\left[z_{ikr}+\log p^{src}_{ik}(a)+\log p^{dst}_{ik}(b)\right],\qquad s_{ab}(\text{none})=0
\tag{11.2}
```

The largest score wins. A fact is emitted only if some word scores above 0. The anchor token of the winning word is returned with it.

Training uses cross-entropy over ordered pairs plus a geometry penalty, $\mathcal L=\mathcal L_{pairs}+w_{phys}\mathcal L_{geometry}$. The answer is not a training target.

## Composition

Each emitted fact costs 1. Let $K_{ab}(u)$ be the least number of facts that derive "$b$ is the $u$ of $a$":

```math
K_{ac}(r\circ s)\leftarrow\min\left(K_{ac}(r\circ s),\ K_{ab}(r)+K_{bc}(s)\right),\qquad a\neq c
\tag{11.3}
```

The table $r\circ s$ works on types (child of child is grandchild) and the gender comes from the last person. It is extracted from the training proofs, not written by hand. A missing entry means no composition.

In the story, Ben is the brother of Ava and Cleo is the daughter of Ben. If the table contains sibling then child gives `un` (nephew or niece), Cleo is the niece of Ava at cost 2.

The solver answers with the single cheapest word. It abstains with `no_path` if nothing derives a word, and with `tie` if two words share the least cost. A costlier rival word is ignored silently, so contradictions in the reading are not reported.

## Results within scope

**Demonstrated, controlled stories, four seeds, new templates, 5 to 10 and 12 relations, trained on 2 to 4** ([record](https://github.com/jalaljafari2009/ERGT-R1/blob/da7d93f3bb93b9b4c30e872642e183e3ce4dbcfd/evidence/E5_NT3.csv), panel `t1`):

| Reader, same solver | Correct of 6,240 | Abstained | Wrong |
| --- | ---: | ---: | ---: |
| ERGT + neighbour transport | 5,921 | 266 | 53 |
| ERGT | 5,636 | 489 | 115 |
| ERGT trained without edge weights | 4,913 | 913 | 414 |
| Transformer reader | 4,827 | 1,101 | 312 |

Tuned settings differ between rows, for example $w_{phys}$ is 0.1 for ERGT and 0.5 for the no-edge version. The rows compare complete readers, not one isolated part.

**Edges matter here.** Randomising the edge weights of the frozen ERGT reader lowered fully correct fact lists from 7,611 to 130 of 9,120 ([record](https://github.com/jalaljafari2009/ERGT-R1/blob/da7d93f3bb93b9b4c30e872642e183e3ce4dbcfd/evidence/NT3_geometry.csv)). This shows that this trained reader relies on them. It does not show that another reader must.

**Open.** Unmarked names, pronouns, free text, relations outside the 20 words.

## Where to look

| Concept | file:function | Check | Status |
| --- | --- | --- | --- |
| Word vectors | [nt3/wordvec.py:PretrainedEmbedding](../../src/ergt/nt3/wordvec.py#L52) | Needs the vector file | Implemented |
| Pointers and score (11.1), (11.2) | [nt3/model.py:AnchorReader.forward](../../src/ergt/nt3/model.py#L110) | `python -m unittest tests.test_handbook_formulas.Composition.test_pair_score_of_the_anchor_reader` | Demonstrated, formula without edge features |
| Reader used in the runs | [nt3/model.py:StencilAnchorReader](../../src/ergt/nt3/model.py#L155) | See `nt3/protocol.py` | Implemented |
| Loss | [nt3/model.py:ERGTText.loss](../../src/ergt/nt3/model.py#L199) | Read the function | Implemented |
| Composition (11.3) | [nt3/kinship.py:solve](../../src/ergt/nt3/kinship.py#L79) | `python -m unittest tests.test_handbook_formulas.Composition.test_least_edge_closure` | Demonstrated, random graphs |
| Rule table | [nt3/kinship.py:derive_type_rules](../../src/ergt/nt3/kinship.py#L55) | Needs CLUTRR data | Implemented |
| Shared substrate | [nt3/runtime.py:self_test](../../src/ergt/nt3/runtime.py#L114) | `python -m ergt.nt3.runtime` | Demonstrated, equal outputs |
