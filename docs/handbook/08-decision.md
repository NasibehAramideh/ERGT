# 08. Why can a cheap path be impossible?

## The state must carry everything the answer is judged on

An answer needs a path with the right register, little deficit and enough mass. These belong to *one* path. So the search state is node, register, deficit and mass:

```math
F_e(v,r,D,m)=\left(\mathrm{dst}_e,\ (r+\Delta_{\lambda_e})\bmod3,\ \min(2,D+D_e),\ m\,\tau_e\zeta_e\right),\qquad v=\mathrm{src}_e
\tag{8.1}
```

$\zeta_e$ counts only when the target is a candidate, otherwise it is 1. The start is $(\text{source},0,0,1)$ at cost 0. All other states cost infinity.

```math
K_{h+1}(y)=\min\left(K_h(y),\ \min_{(x,e):F_e(x)=y}\{K_h(x)+a_e\}\right)
\tag{8.2}
```

Paths stop at the first candidate. There are at most $\min(40,\,N-1)$ steps for $N$ named nodes. Then for candidate $c$ with required register $r_c$:

```math
C(c)=\min_{D\le1,\ m\ge0.5}K(v_c,r_c,D,m)
\tag{8.3}
```

```math
\mathrm{answer}=\begin{cases}\arg\min_cC(c)&\text{if }C(A)\ne C(B)\text{ and not }(\text{both finite and }\lvert C(A)-C(B)\rvert<0.2)\\ \text{abstain}&\text{otherwise}\end{cases}
\tag{8.4}
```

If only one candidate has a valid path, it wins without a margin.

**Why the result is trustworthy.** Every finite $K$ belongs to a real path that reaches exactly that state. True at the start, and each update extends one such path by one event. So $C(c)$ is the cost of a path that exists in the admitted graph. This says nothing about whether the admitted facts are correct.

## The base example

$C(A)=48$, $C(B)=44$, answer B. After the edit $C(B)=\infty$, answer A.

## A shortcut that breaks the rules

Take five facts. Both candidates need register 2.

| Path | Cost | Deficit | Mass | Valid |
| --- | ---: | ---: | ---: | --- |
| S to A | 16 | 0 | 1 | Yes |
| S to X to B | 22 | 0 | 1 | Yes |
| S to Y to B | 10 | 2 | 0.25 | No |

The correct answer is A, since $16<22$. Suppose instead that we keep the least cost, the best mass and the least deficit separately. For B that gives cost 10 from the shortcut, and mass 1 and deficit 0 from the other path. B seems to win at 10. No such path exists.

The repository keeps both rules:

- **Path-consistent**, equations (8.1) to (8.4), used by the reader.
- **Original**, separate extrema per node and register. It is kept for comparison. It also does not stop at the first candidate.

**Demonstrated, with the same trained readings.** On four fresh-seed corridor panels the original rule solved 1,535 of 2,048 supported problems and the path rule 2,046. Even on the true facts the original rule solves only 1,536 ([counts](https://github.com/jalaljafari2009/ERGT-R1/blob/da7d93f3bb93b9b4c30e872642e183e3ce4dbcfd/evidence/E1_decoders.csv), split `test_id_fresh`). That loss comes from the rule, not from reading. A published [example](https://github.com/jalaljafari2009/ERGT-R1/blob/da7d93f3bb93b9b4c30e872642e183e3ce4dbcfd/evidence/E1_example.md) shows it on one problem.

## A simplification after rounding

Rounded events have $\tau,\zeta\in\{1,0.25\}$ and $D\in\{0,2\}$. A single degraded event then breaks its path. So one may delete degraded events and search over node and register only. The test confirms equal costs. The full state is still needed for facts with intermediate values, for example two transmissions of 0.75.

## Soft version, for training only

A minimum has poor gradients. Training uses

```math
\mathrm{softmin}_\theta(x)=-\theta\log\sum_{k=1}^{K}e^{-x_k/\theta},\qquad \min x-\theta\log K\le\mathrm{softmin}_\theta(x)\le\min x
\tag{8.5}
```

with $\theta=0.35$. Every probability $p$ becomes a cost $-\theta\log\max(p,\epsilon)$. An event costs

```math
b_e=\tilde a_e+0.15\tanh(H^{soft}_e-\bar H^{soft})-\theta\log\max(f_e,\epsilon)
\tag{8.6}
```

where $f_e$ is the product of presence, gate, open probability, $\sigma(10(\tilde\tau_e-0.5))$, $\sigma(10(1-\tilde D_e))$ and $\sigma(10(\zeta^{eff}_e-0.5))$. Here $\zeta^{eff}_e=1-t_e+t_e\tilde\zeta_e$, and $t_e$ is the probability that the target is a candidate, cut at 1. The recursion is

```math
J_{h+1}(j,r)=\mathrm{softmin}_\theta\left(J_h(j,r),\ \left\{J_h(i,r-\Delta_\lambda)-\theta\log p^{src}_{ei}+b_e-\theta\log p_{e\lambda}-\theta\log p^{dst}_{ej}\right\}_{i,e,\lambda}\right)
\tag{8.7}
```

Finally $\mathrm{cost}_c=\mathrm{softmin}_{j,r}(J(j,r)-\theta\log(p_c(j)\,p_c(r)))$. The three logits are $-\mathrm{cost}_A$, $-\mathrm{cost}_B$ and

```math
\mathrm{logit}_{abstain}=\min(-\mathrm{cost}_A,-\mathrm{cost}_B)-2
\tag{8.8}
```

Two differences from the hard rule matter. The soft version tests each event alone and does not add deficit or multiply mass along the path. And by (8.8) abstention is never its largest score. Its probability is at most $1/(1+2e^2)=0.063$. **Real abstentions come only from the hard rule.** Do not read the argmax of `native_answer_logits` as an answer.

## Where to look

| Concept | file:function | Check | Status |
| --- | --- | --- | --- |
| Path rule (8.1) to (8.4) | [a3/constrained_replica.py:constrained_replica](../../src/ergt/a3/constrained_replica.py#L16) | `python -m unittest tests.test_handbook_formulas.Decision.test_hard_decision_keeps_one_path` | Demonstrated, random acyclic graphs |
| Second solver | [a3/reference_solver.py:reference_solve](../../src/ergt/a3/reference_solver.py#L14) | Same test | Demonstrated, same graphs |
| Original rule | [core/native_solver.py:hard_min_plus_typed_boundary_solve](../../src/ergt/core/native_solver.py#L1229) | `python -m unittest tests.test_handbook_formulas.Decision.test_worked_example_and_the_infeasible_shortcut` | Demonstrated, one counterexample |
| Rounded domain | [a3/constrained_replica.py:constrained_replica](../../src/ergt/a3/constrained_replica.py#L16) | `python -m unittest tests.test_handbook_formulas.Decision.test_measured_fields_make_feasibility_a_filter` | Demonstrated, random acyclic graphs |
| Softmin (8.5) | [core/native_solver.py:_soft_min](../../src/ergt/core/native_solver.py#L618) | `python -m unittest tests.test_handbook_formulas.Decision.test_softmin_bounds` | Demonstrated, formula |
| Soft solver (8.6) to (8.8) | [core/native_solver.py:soft_min_plus_typed_boundary_solve](../../src/ergt/core/native_solver.py#L1145) | `python -m unittest tests.test_handbook_formulas.Decision.test_soft_solver` | Demonstrated, formula |
| Cyclic graphs | [a3/constrained_replica.py:constrained_replica](../../src/ergt/a3/constrained_replica.py#L16) | None | Open: the step limit was chosen for acyclic inputs |
