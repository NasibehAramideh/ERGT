# 09. What is learned, and from which labels?

Learned: embeddings, projections, the scale and offset of each law, event heads, question heads. Not learned: the measurements' form, the mesh, the endpoint rule, the rounding, the solver.

## The objective

With teacher weight $t$ and answer weight 1:

```math
\mathcal L=\mathcal L_{answer}+2t\left(\mathcal L_{structure}+\mathcal L_{fields}+\mathcal L_{binding}+\mathcal L_{margin}\right)+0.5\,\mathcal L_{geometry}
\tag{9.1}
```

| Term | Mean of | Content |
| --- | ---: | --- |
| $\mathcal L_{answer}$ | 1 | Cross-entropy of the soft solver's three logits |
| $\mathcal L_{structure}$ | 12 | Entities, question roles, pair relation, event relation, event source and target, question source, candidates, question anchors, boundary, boundary token, edge strength |
| $\mathcal L_{fields}$ | 5 | Cost, open flag, transmission, deficit, terminal factor at labelled anchors |
| $\mathcal L_{binding}$ | 5 | Corrected cost, path gate mean and worst, worst path gate of each example, chain binding, mesh support |
| $\mathcal L_{margin}$ | 6 | Distance of each value from its rounding boundary |
| $\mathcal L_{geometry}$ | 5 | Deficit (2.5), transport rows sum to 1, use of worlds, routing balance, differences between worlds |

Only $\mathcal L_{answer}$ and $\mathcal L_{geometry}$ need no fact labels.

## The teacher fades, but not completely

```math
t(\text{step})=\begin{cases}1&\text{step}\le300\\ \dfrac{1800-\text{step}}{1500}&\text{after}\end{cases}
\tag{9.2}
```

Some terms keep a floor of $0.5$. With $g=\max(0,\,0.5-t)$ the trainer adds

```math
g\left(\tfrac16(\mathcal L_{boundary}+\mathcal L_{boundary\ token})+\tfrac16\mathcal L_{event\ relation}+\tfrac25\mathcal L_{cost}+\tfrac25\mathcal L_{corrected\ cost}+2\,\mathcal L_{margin}\right)
\tag{9.3}
```

So fact labels are used until the last step. AdamW runs for 1,800 steps with batch 8, gradient norm at most 1 and base rate 0.0025:

```math
\mathrm{lr}(\text{step})=0.0025\cdot\begin{cases}1&\text{step}\le900\\0.1+0.45\left(1+\cos\left(\pi\frac{\text{step}-900}{900}\right)\right)&\text{after}\end{cases}
\tag{9.4}
```

## What it needs

It needs the anchors, endpoints, relation words, costs and question roles of the training problems. The program that generates A3 provides them.

**Demonstrated, on A3 development data, negative.** ERGT trained on answers alone solved 0 of 512 supported short problems over four seeds and always abstained ([record](https://github.com/jalaljafari2009/ERGT-R1/blob/da7d93f3bb93b9b4c30e872642e183e3ce4dbcfd/evidence/E2_A3.csv), row `answer_only`). The training problems had 2 to 8 steps. With fact labels, ERGT solved 510 of 512 fresh corridor problems of 32 steps ([record](https://github.com/jalaljafari2009/ERGT-R1/blob/da7d93f3bb93b9b4c30e872642e183e3ce4dbcfd/evidence/E2_A3.csv), `kernel_identity`, `test_id_fresh`).

**Open.** Learning facts from weaker labels, and lowering the number of labelled problems.

## Gradients through rounding

Rounded values pass forward and unrounded gradients pass backward, the straight-through method: $y=x+\mathrm{stopgrad}(\mathrm{round}(x)-x)$. The same trick is used for the top-16 mask and the mesh floor.

## A trap for people who build models by hand

`ERGT43Config(raw_input_contract=None)` is accepted, but `NativeGeometricBoundaryModel` then calls a method that does not exist and stops with `AttributeError`. Always pass a contract, as `make_config` does.

## Where to look

| Concept | file:function | Check | Status |
| --- | --- | --- | --- |
| Total (9.1) | [core/native_solver.py:native_geometric_training_loss](../../src/ergt/core/native_solver.py#L1943) | `python -m unittest tests.test_handbook_formulas.Training.test_total_loss_is_the_written_sum` | Demonstrated, sum of parts |
| Structure terms | [core/physics_core.py:physics_native_training_loss](../../src/ergt/core/physics_core.py#L1230) | Same test, weights only | Demonstrated, sum of parts |
| Chain binding | [core/native_solver.py:registered_event_chain_binding_loss](../../src/ergt/core/native_solver.py#L1755) | Read the function | Implemented, not tested here |
| Mesh support | [core/native_solver.py:registered_multiscale_chain_support_loss](../../src/ergt/core/native_solver.py#L1832) | Read the function | Implemented, not tested here |
| Margins | [core/native_solver.py:registered_measurement_margin_loss](../../src/ergt/core/native_solver.py#L1678) | Read the function | Implemented, not tested here |
| Teacher (9.2) | [a3/training_support.py:teacher_weight_at](../../src/ergt/a3/training_support.py#L56) | `python -m unittest tests.test_handbook_formulas.Training.test_schedules_and_floors` | Demonstrated, formula |
| Floors (9.3) | [a3/field_supervision_floor.py:apply_field_floor](../../src/ergt/a3/field_supervision_floor.py#L20), [a3/training_support.py:apply_boundary_floor](../../src/ergt/a3/training_support.py#L99) | Same test | Demonstrated, formula |
| Rate (9.4) | [a3/a3_train.py:lr_multiplier](../../src/ergt/a3/a3_train.py#L45) | Same test | Demonstrated, formula |
| Trainer | [a3/a3_train.py:main](../../src/ergt/a3/a3_train.py#L65) | See `docs/REPRODUCE.md` | Implemented, needs a long run |
