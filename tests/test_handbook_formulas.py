"""Numeric checks of the formulas in docs/handbook.

Each test writes a handbook formula again, in plain Python loops, evaluates it on small
random input and compares it with the repository function. No weights are needed.

    python -m unittest tests.test_handbook_formulas
"""
import itertools
import json
import math
import random
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
torch.set_num_threads(2)

from ergt.a3.constrained_replica import constrained_replica  # noqa: E402
from ergt.a3.kernels import build_model  # noqa: E402
from ergt.a3.prototype_benchmark import A3, Edge, compose, decoupled_recursion, parse_raw  # noqa: E402
from ergt.a3.reference_solver import edit_fact, reference_solve  # noqa: E402
from ergt.core import native_solver, physics_core, product_geodesic  # noqa: E402
from ergt.core.data_schema import TrainOnlyTokenizer, apply_relation  # noqa: E402
from ergt.core.matched_data import RawTokenInputContract, raw_token_fingerprint_id  # noqa: E402
from ergt.core.native_solver import ERGT43Config, _dyadic_path_edges, registered_hard_action  # noqa: E402
from ergt.core.world_contract import ROLE_WORLD_ASSIGNMENTS  # noqa: E402

EPS = 1e-6
INF = float("inf")
BASE = (ROOT / "examples" / "a3" / "base.txt").read_text(encoding="utf-8")
RELATION_WORLDS = ROLE_WORLD_ASSIGNMENTS["relation"]


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def logit(p):
    return math.log(p / (1 - p))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def unit(v, eps=EPS):
    size = max(math.sqrt(dot(v, v)), eps)
    return [x / size for x in v]


def softmin(values, tau):
    low = min(values)
    return low - tau * math.log(sum(math.exp(-(v - low) / tau) for v in values))


class Recorder(physics_core.PhysicsNativeSubstrate):
    """The reference substrate, keeping what each field step saw."""

    def _pair_observables(self, psi, identity, valid, deficit):
        obs = super()._pair_observables(psi, identity, valid, deficit)
        self.steps.append({"psi": psi, "deficit": deficit, "obs": obs})
        return obs

    def _bulk_boundary_deficit(self, psi, transport, valid):
        self.transports.append(transport)
        return super()._bulk_boundary_deficit(psi, transport, valid)


def small_substrate(top_k=4, seed=0):
    torch.manual_seed(seed)
    config = physics_core.ERGT42Config(vocab_size=30, max_tokens=32, hidden_dim=8, psi_rank=4, sparse_top_k=top_k,
                                       identity_fibre_dim=64)
    model = Recorder(config).double().eval()
    with torch.no_grad():
        model.world_log_scale.normal_()
        model.world_bias.normal_()
    return model


def fibre(tokens):
    return torch.tensor([identity_code(t) for t in tokens], dtype=torch.float64)[None]


def identity_code(token):
    value = raw_token_fingerprint_id(token) % (1 << 64)
    return [(1 if value >> bit & 1 else -1) / 8 for bit in range(64)]


def hamming(a, b):
    return bin((raw_token_fingerprint_id(a) ^ raw_token_fingerprint_id(b)) & ((1 << 64) - 1)).count("1")


WORDS = "x a r b ; b s c ; x a".split()


def run_small(model, tokens=WORDS, pad=2):
    ids = torch.tensor([[2 + sorted(set(tokens)).index(t) for t in tokens] + [0] * pad])
    mask = torch.tensor([[True] * len(tokens) + [False] * pad])
    identity = torch.cat((fibre(tokens), torch.zeros(1, pad, 64, dtype=torch.float64)), dim=1)
    model.steps, model.transports = [], []
    with torch.no_grad():
        return model(ids, mask, identity_fibre=identity), mask


def contract():
    words = sorted(set(BASE.split()))
    tokenizer = TrainOnlyTokenizer({"<pad>": 0, "<unk>": 1, **{word: i + 2 for i, word in enumerate(words)}}, 16)
    return RawTokenInputContract.from_tokenizer(tokenizer), tokenizer.vocab_size


def tiny_a3_model(variant="kernel_identity", seed=0):
    torch.manual_seed(seed)
    raw, size = contract()
    return build_model(ERGT43Config(vocab_size=size, max_tokens=768, hidden_dim=16, psi_rank=8,
                                    raw_input_contract=raw), variant).eval()


def encode(text):
    ids = torch.tensor([[raw_token_fingerprint_id(t) for t in text.split()]], dtype=torch.int64)
    return ids, torch.ones_like(ids, dtype=torch.bool)


class Measurements(unittest.TestCase):
    def near(self, a, b, places=9):
        self.assertAlmostEqual(float(a), float(b), places=places)

    def test_identity_distance_is_hamming_distance(self):
        ids, mask = encode("node_320 shifts node_173 node_320")
        _, identity = native_solver.RawTokenInputAdapter(contract()[0])(ids, mask)
        words = "node_320 shifts node_173 node_320".split()
        for i, j in itertools.product(range(4), repeat=2):
            d2 = float((identity[0, i] - identity[0, j]).square().sum())
            self.near(d2, hamming(words[i], words[j]) / 16, 5)

    def test_pair_measurements_laws_and_gate(self):
        model = small_substrate()
        out, mask = run_small(model)
        step = model.steps[1]                      # a step whose reconstruction deficit is not zero
        psi, deficit, obs = step["psi"][0].tolist(), step["deficit"][0].tolist(), step["obs"]
        n, total = len(WORDS), mask.size(1)
        self.assertGreater(max(deficit), 0)
        linear = lambda layer: [layer(torch.tensor(row, dtype=torch.float64)).tolist() for row in psi]
        with torch.no_grad():
            cl, cr = linear(model.coherence_left), linear(model.coherence_right)
            rl, rr = linear(model.reconstruct_left), linear(model.reconstruct_right)
            s = [sigmoid(v[0]) for v in linear(model.stability_head)]
        raw = [dot(row, row) / len(row) for row in psi]
        rho = [value / max(max(raw), EPS) for value in raw]
        C = [[min(1, max(EPS, (1 + dot(unit(cl[i]), unit(cr[j]))) / 2)) for j in range(total)] for i in range(total)]
        R = [[sigmoid(2 * dot(unit(rl[i]), unit(rr[j]))) for j in range(total)] for i in range(total)]
        order, novelty = [], []
        for i in range(n):
            weights = [math.exp(C[i][j]) for j in range(n) if j != i]
            p = [w / sum(weights) for w in weights]
            order.append(min(1, max(EPS, 1 + sum(q * math.log(q) for q in p) / math.log(n - 1))))
            novelty.append(min(1, max(EPS, 1 - max(C[i][j] for j in range(n) if j != i))))
        scale, bias = model.world_log_scale.exp().tolist(), model.world_bias.tolist()
        with torch.no_grad():
            laws, gate = model._world_potentials(obs)[0], model._phi_gate(obs)[0]
        for i, j in itertools.product(range(n), repeat=2):
            if i == j:
                continue
            m = dict(C=C[i][j], R=R[i][j], I=math.exp(-hamming(WORDS[i], WORDS[j]) / 8),
                     L=math.exp(-abs(i - j) / 5), D=1 - math.exp(-abs(i - j) / 18), S=math.sqrt(s[i] * s[j]),
                     drho=abs(rho[i] - rho[j]), G=math.exp(-abs(rho[i] - rho[j])),
                     O=max(EPS, math.sqrt(order[i] * order[j])), N=novelty[j], F=sigmoid(4 * (rho[i] - rho[j])),
                     B=math.exp(-(deficit[i] + deficit[j]) / 2))
            names = dict(C="coherence", R="reconstruction", I="identity_overlap", L="locality", D="bridge",
                         S="stability", drho="density_delta", G="gradient_fit", O="order", N="novelty",
                         F="density_flow", B="boundary_reconstructibility")
            for key, name in names.items():
                self.near(obs[name][0, i, j], m[key], 6)
            g = dict(m)
            z = (g["L"] * g["G"] * g["S"], max(EPS, math.sqrt(g["C"] * g["I"])) * g["O"], g["R"] * g["B"],
                 g["S"] * g["I"] * (1 + g["L"]) / 2, g["D"] * max(g["C"], g["I"]) * g["R"], g["drho"] * g["S"],
                 g["N"] * (1 + g["D"]) / 2, g["F"] * (1 + g["C"]) / 2)
            for w in range(8):
                clipped = min(1 - 1e-5, max(1e-5, z[w]))
                self.near(laws[w, i, j], sigmoid(scale[w] * logit(clipped) + bias[w]), 6)
            phi = math.prod(max(EPS, g[k]) for k in "CRSGOB") ** (1 / 6)
            self.near(gate[i, j], phi, 6)

    def test_order_is_small_by_construction(self):
        """Logits lie in [0, 1], so a row's entropy stays close to its maximum."""
        for n, limit in ((10, 0.06), (100, 0.03), (700, 0.02)):
            worst = 0
            for high in range(1, n):
                total = high * math.e + n - high
                entropy = math.log(total) - high * math.e / total
                worst = max(worst, 1 - entropy / math.log(n))
            self.assertLess(worst, limit)

    def test_worked_numbers(self):
        """Chapters 4 to 6, illustrative values: gate .421, edge .303, length 1.194, action 1.319, feedback .873."""
        model = small_substrate()
        with torch.no_grad():
            model.world_log_scale.zero_()
            model.world_bias.zero_()
            value = dict(coherence=.9, reconstruction=.8, stability=.9, gradient_fit=.95, order=.01,
                         boundary_reconstructibility=.9, locality=.5, bridge=.5, density_delta=.05,
                         identity_overlap=.02, novelty=.1, density_flow=.5)
            obs = {key: torch.full((1, 1, 1), v, dtype=torch.float64) for key, v in value.items()}
            gate = float(model._phi_gate(obs))
            edge = gate * float(model._world_potentials(obs)[0, 2, 0, 0])
        self.near(gate, .421, 3)
        self.near(edge, .303, 3)
        length = -math.log(edge)
        budget = 2 * (1 + 8 / 122)
        self.near(length, 1.194, 3)
        self.near(budget, 2.131, 3)
        self.near(length + .75 * .1 + .5 * .1, 1.319, 3)
        kappa = sigmoid(1.5)
        self.near(kappa, .818, 3)
        self.near(1 - (1 - edge) * (1 - kappa), .873, 3)

    def test_memory_length_cone_admission_action_transport_update(self):
        model = small_substrate(top_k=4)
        out, mask = run_small(model)
        n, total = len(WORDS), mask.size(1)
        with torch.no_grad():
            memory = None
            for number, step in enumerate(model.steps):
                obs = step["obs"]
                fresh = model._world_potentials(obs)[0] * model._phi_gate(obs)[0]
                memory = fresh if number == 0 else 0.45 * memory + 0.55 * fresh
                memory = memory * obs["off_diagonal"][0]
            last = model.steps[-1]["psi"]
            speed = [1.25 + 2 * sigmoid(v) for v in model.velocity_head(last)[0, :, 0].tolist()]
        obs = model.steps[-1]["obs"]
        for w in range(8):
            for i in range(n):
                valid = [j for j in range(n) if j != i]
                top = set(sorted(valid, key=lambda j: -memory[w, i, j])[:4])
                actions = {}
                for j in range(n):
                    E = float(memory[w, i, j])
                    self.near(out["world_edge_weight"][0, w, i, j], E)
                    length = 30.0 if i == j else -math.log(max(E, EPS))
                    budget = speed[i] * (1 + abs(i - j) / (n - 1))
                    inside = length <= budget
                    self.near(out["world_edge_length"][0, w, i, j], length)
                    self.near(out["world_cone_budget"][0, 0, i, j], budget)
                    action = (length + 0.75 * (1 - float(obs["boundary_reconstructibility"][0, i, j]))
                              + 0.5 * (1 - float(obs["stability"][0, i, j])) + (0 if inside else 8))
                    self.near(out["world_action"][0, w, i, j], action)
                    admitted = j in top and inside
                    self.assertEqual(bool(out["world_program_mask"][0, w, i, j]), admitted)
                    if admitted or i == j:
                        actions[j] = action
                shift = min(actions.values())
                mass = sum(math.exp(-(a - shift) / 0.72) for a in actions.values())
                for j in range(total):
                    want = math.exp(-(actions[j] - shift) / 0.72) / mass if j in actions else 0
                    self.near(out["world_transport"][0, w, i, j], want)
        pi = torch.zeros_like(last)
        with torch.no_grad():
            for number, step in enumerate(model.steps):            # the field recurrence, step by step
                psi, T = step["psi"], model.transports[number]
                message = sum(T[:, w] @ model.world_message_map[w](psi) for w in range(8)) / 8
                pi = 0.55 * pi + 0.45 * model.field_update(torch.cat((psi, message), -1))
                after = model.field_norm(psi + pi) * mask[..., None]
                want = model.steps[number + 1]["psi"] if number < 2 else out["psi"]
                self.assertTrue(torch.allclose(after, want, atol=1e-10))
                average = T.mean(1)
                miss = [(model.bulk_decoder(reach @ after) - after).square().mean(-1) for reach in
                        (average, average @ average)]
                deficit = (miss[0] + miss[1]) / 2 * mask
                want = model.steps[number + 1]["deficit"] if number < 2 else out["bulk_boundary_deficit"]
                self.assertTrue(torch.allclose(deficit, want, atol=1e-10))


class Geometry(unittest.TestCase):
    def outputs(self, variant="ergt", seed=0, **options):
        model = tiny_a3_model(variant, seed)
        ids, mask = encode(BASE)
        with torch.no_grad():
            return model, model.forward_with_intervention(ids, mask, intervention=options.get("intervention", "full"),
                                                          intervention_seed=3)

    def test_event_feedback_and_mesh_floor(self):
        model, out = self.outputs()
        kappa = sigmoid(model.field_inducer.event_backreaction_gain.item())
        base, direct = out["world_edge_weight"][0], out["direct_program_world_edge_weight"][0]
        n = base.size(-1)
        q = out["event_pair_presence"][0]
        off = 1 - torch.eye(n)
        for w in range(8):
            drive = kappa * q if w in RELATION_WORLDS else 0 * q
            want = (1 - (1 - base[w]) * (1 - drive)) * off
            self.assertTrue(torch.allclose(direct[w], want, atol=1e-6))
        for w, i, j in [(w, i, j) for w in range(8) for i in range(0, n, 7) for j in range(n) if i != j]:
            gap = abs(i - j)
            mesh = gap & (gap - 1) == 0 and gap <= 512
            want = max(float(direct[w, i, j]), 0.35) if mesh and w in RELATION_WORLDS else float(direct[w, i, j])
            self.assertAlmostEqual(float(out["program_world_edge_weight"][0, w, i, j]), want, places=5)

    def test_mesh_opens_every_connectivity_gate(self):
        """-ln 0.35 < 1.25, so mesh links always pass the cone and every bound event is connected."""
        self.assertLess(-math.log(0.35), 1.25)
        worst = max(len(_dyadic_path_edges(0, gap)) for gap in range(1, 768))
        self.assertLessEqual(worst, 9)
        for variant, seed in (("ergt", 1), ("kernel_identity", 2)):
            for name in ("full", "random_geometry"):
                _, out = self.outputs(variant, seed, intervention=name)
                self.assertTrue(bool(out["event_world_hard_gate"][out["event_valid_mask"]].all()))
                self.assertTrue(bool((out["event_world_gate"][out["event_valid_mask"]] > 0).all()))

    def test_closure_is_two_searches_on_token_world_nodes(self):
        rng = torch.Generator().manual_seed(5)
        T, W, K, steps = 7, 3, 2, 12
        action = torch.rand(1, W, T, T, generator=rng, dtype=torch.float64) * 4
        weight = torch.rand(1, W, T, T, generator=rng, dtype=torch.float64)
        sparse = torch.rand(1, W, T, T, generator=rng) < 0.3
        cone = torch.rand(1, W, T, T, generator=rng) < 0.7
        route = torch.softmax(torch.rand(1, W, generator=rng, dtype=torch.float64), -1)
        authorized = torch.tensor([True, True, False])
        pairs = list(itertools.product(range(T), repeat=2))
        arguments = dict(world_action=action, world_weight=weight, world_sparse_mask=sparse, world_cone=cone,
                         valid_token_mask=torch.ones(1, T, dtype=torch.bool),
                         active_worlds=torch.ones(W, dtype=torch.bool), authorized_worlds=authorized,
                         role_route=route, event_source=torch.tensor([[a for a, _ in pairs]]),
                         event_target=torch.tensor([[b for _, b in pairs]]), max_steps=steps, sparse_top_k=K,
                         backbone_levels=2, world_transition_cost=0.15, temperature=0.35)
        out = product_geodesic.product_manifold_geodesic_closure(**arguments)
        links = []
        for w, i in itertools.product((0, 1), range(T)):
            allowed = [j for j in range(T) if sparse[0, w, i, j] and cone[0, w, i, j]]
            chosen = set(sorted(allowed, key=lambda j: float(action[0, w, i, j]))[:K])
            chosen |= {i + d for d in (-2, -1, 1, 2) if 0 <= i + d < T and cone[0, w, i, i + d]}
            links += [(w, i, j, float(action[0, w, i, j]), float(weight[0, w, i, j])) for j in chosen]
        alpha = [float(route[0, w]) / float(route[0, :2].sum()) for w in (0, 1)]
        for e, (a, b) in enumerate(pairs):
            H = {(w, i): 0.0 if i == a else INF for w in (0, 1) for i in range(T)}
            U = {(w, i): alpha[w] if i == a else 0.0 for w in (0, 1) for i in range(T)}
            for _ in range(60):
                for w, i, j, cost, capacity in links:
                    H[w, j] = min(H[w, j], H[w, i] + cost)
                    U[w, j] = max(U[w, j], min(U[w, i], capacity))
                for w, i in itertools.product((0, 1), range(T)):
                    H[w, i] = min(H[w, i], H[1 - w, i] + 0.15)
                    U[w, i] = max(U[w, i], min(U[1 - w, i], math.exp(-0.15)))
            best = min(H[0, b], H[1, b])
            self.assertEqual(bool(out.hard_gate[0, e]), best < INF)
            if best < INF:
                self.assertAlmostEqual(float(out.hard_action[0, e]), best, places=9)
            self.assertAlmostEqual(float(out.soft_gate[0, e]), max(U[0, b], U[1, b]), places=9)
        from ergt.optimized.frontier import frontier_geodesic_closure
        with torch.no_grad():
            fast = frontier_geodesic_closure(**arguments)
        for name in ("soft_action", "hard_action", "soft_gate", "hard_gate", "path_hops"):
            self.assertTrue(torch.equal(getattr(out, name), getattr(fast, name)), name)

    def test_local_field_does_not_see_the_edges(self):
        """ERGT (`kernel_identity`): changing edge weights leaves psi and all decoded event fields unchanged."""
        _, full = self.outputs("kernel_identity", 4)
        keys = ("psi", "event_local_action", "event_hard_action", "event_measured_transmission_pair",
                "event_source_index", "event_target_index", "event_relation_probability", "boundary_logits")
        for name in ("random_geometry", "shuffled_geometry", "no_phi"):
            _, other = self.outputs("kernel_identity", 4, intervention=name)
            self.assertFalse(torch.equal(full["world_edge_weight"], other["world_edge_weight"]))
            for key in keys:
                self.assertTrue(torch.equal(full[key], other[key]), f"{name}: {key}")
        _, a = self.outputs("ergt", 4)
        _, b = self.outputs("ergt", 4, intervention="random_geometry")
        self.assertFalse(torch.equal(a["psi"], b["psi"]))       # neighbour transport does see them

    def test_endpoints_are_first_mentions_of_the_neighbours(self):
        _, out = self.outputs("kernel_identity", 6)
        words = BASE.split()
        for slot, anchor in enumerate(out["selected_event_indices"][0].tolist()):
            if 0 < anchor < len(words) - 1:
                self.assertEqual(int(out["event_source_index"][0, slot]), words.index(words[anchor - 1]))
                self.assertEqual(int(out["event_target_index"][0, slot]), words.index(words[anchor + 1]))


class Decision(unittest.TestCase):
    config = ERGT43Config(vocab_size=10, max_tokens=8)

    def test_rounding_absorbs_the_geometric_correction(self):
        rng = random.Random(1)
        for _ in range(500):
            a, h = rng.uniform(0.1, 20), rng.uniform(-0.15, 0.15)
            cell = max(0.5, 0.5 * round(a / 0.5))
            self.assertAlmostEqual(float(registered_hard_action(torch.tensor(a), self.config)), cell, places=5)
            self.assertAlmostEqual(float(registered_hard_action(torch.tensor(cell + h), self.config)), cell, places=5)

    def test_softmin_bounds(self):
        rng = random.Random(2)
        for _ in range(200):
            values, tau = [rng.uniform(0, 9) for _ in range(rng.randint(1, 9))], rng.uniform(0.05, 2)
            got = float(native_solver._soft_min(torch.tensor(values, dtype=torch.float64), dim=0, temperature=tau))
            self.assertAlmostEqual(got, softmin(values, tau), places=9)
            self.assertLessEqual(got, min(values) + 1e-12)
            self.assertGreaterEqual(got, min(values) - tau * math.log(len(values)) - 1e-9)

    def test_soft_solver(self):
        torch.manual_seed(3)
        T, K, tau, eps = 5, 4, 0.35, 1e-6
        d = dict(dtype=torch.float64)
        fields = {"source_logits": torch.randn(1, T, **d), "candidate_logits": torch.randn(1, 2, T, **d),
                  "boundary_logits": torch.randn(1, 2, 3, **d),
                  "event_source_probability": torch.softmax(torch.randn(1, K, T, **d) * 3, -1),
                  "event_target_probability": torch.softmax(torch.randn(1, K, T, **d) * 3, -1),
                  "event_relation_probability": torch.softmax(torch.randn(1, K, 3, **d), -1) * 0.9,
                  "event_action": torch.rand(1, K, **d) * 4}
        for name in ("event_presence", "event_world_gate", "event_cone", "event_transmission_pair",
                     "event_boundary_deficit_pair", "event_terminal_mass_pair"):
            fields[name] = torch.rand(1, K, **d)
        logits, cost = native_solver.soft_min_plus_typed_boundary_solve(
            fields, max_hops=3, temperature=tau, transmission_floor=0.5, boundary_deficit_ceiling=1.0,
            terminal_mass_floor=0.5, eps=eps)
        f = {key: value[0].tolist() for key, value in fields.items()}
        soft = lambda row: [math.exp(v) / sum(map(math.exp, row)) for v in row]
        source, cand, bound = soft(f["source_logits"]), list(map(soft, f["candidate_logits"])), list(
            map(soft, f["boundary_logits"]))
        price = lambda p: -tau * math.log(max(p, eps))
        base = []
        for e in range(K):
            hit = min(1, sum(f["event_target_probability"][e][t] * (cand[0][t] + cand[1][t]) for t in range(T)))
            zeta = 1 - hit + hit * f["event_terminal_mass_pair"][e]
            feasible = (f["event_presence"][e] * f["event_world_gate"][e] * f["event_cone"][e]
                        * sigmoid(10 * (f["event_transmission_pair"][e] - 0.5))
                        * sigmoid(10 * (1 - f["event_boundary_deficit_pair"][e])) * sigmoid(10 * (zeta - 0.5)))
            base.append(f["event_action"][e] + price(feasible))
        J = {(t, r): price(source[t]) if r == 0 else 1e4 for t in range(T) for r in range(3)}
        delta = (1, 2, 0)
        for _ in range(3):
            new = {}
            for t, r in J:
                terms = [J[t, r]]
                for e, k, i in itertools.product(range(K), range(3), range(T)):
                    terms.append(J[i, (r - delta[k]) % 3] + price(f["event_source_probability"][e][i]) + base[e]
                                 + price(f["event_relation_probability"][e][k])
                                 + price(f["event_target_probability"][e][t]))
                new[t, r] = softmin(terms, tau)
            J = new
        want = [softmin([J[t, r] + price(cand[c][t] * bound[c][r]) for t, r in J], tau) for c in (0, 1)]
        for c in (0, 1):
            self.assertAlmostEqual(float(cost[0, c]), want[c], places=8)
            self.assertAlmostEqual(float(logits[0, c]), -want[c], places=8)
        self.assertAlmostEqual(float(logits[0, 2]), -max(want) - 2, places=8)   # abstain logit: never the largest

    @staticmethod
    def brute(edges, source, pair, bounds, floor=0.5, ceiling=1.0, margin=0.2):
        """All walks, candidates absorbing: C(c) is the least action over walks that are valid as a whole."""
        delta = {A3[0]: 0, A3[1]: 1, A3[2]: 2}
        cost, walks = [INF, INF], [(source, 0, 0.0, 1.0, 0.0)]
        while walks:
            node, r, a, m, d = walks.pop()
            if node in pair:
                c = pair.index(node)
                if r == delta[bounds[c]] and m >= floor and d <= ceiling:
                    cost[c] = min(cost[c], a)
                continue
            walks += [(e.target, (r + delta[e.relation]) % 3, a + e.action, m * e.transmission * e.terminal,
                       d + e.deficit) for e in edges if e.source == node]
        if cost[0] == cost[1] or (max(cost) < INF and abs(cost[0] - cost[1]) < margin):
            return 2, cost
        return (0 if cost[0] < cost[1] else 1), cost

    def test_hard_decision_keeps_one_path(self):
        rng, answers = random.Random(4), set()
        for _ in range(300):
            edges = [Edge(i, j, rng.choice(A3), rng.randint(1, 5), rng.choice((1.0, 1.0, 0.25, 0.75)),
                          rng.choice((0, 0, 1, 2)), rng.choice((1.0, 0.25)) if j in (5, 6) else 1.0)
                     for i in range(6) for j in range(i + 1, 7) if rng.random() < 0.6]
            bounds = (rng.choice(A3), rng.choice(A3))
            answer, cost = self.brute(edges, 0, (5, 6), bounds)
            got = constrained_replica(edges, 0, (5, 6), bounds, action_margin=0.2, max_hops=40)
            self.assertEqual((got["answer"], [INF if c is None else c for c in got["candidate_valid_action"]]),
                             (answer, cost))
            second = reference_solve(edges, 0, (5, 6), bounds, max_hops=40, mass_floor=0.5, deficit_ceiling=1.0,
                                     margin=0.2)
            self.assertEqual((second["answer"], second["costs"]), (answer, cost))
            answers.add(answer)
        self.assertEqual(answers, {0, 1, 2})

    def test_register_step(self):
        for left, right in itertools.product(range(3), repeat=2):          # keeps, raises, shifts = +0, +1, +2
            self.assertEqual(compose(A3[left], A3[right]), A3[(left + right) % 3])
        for register, (relation, delta) in itertools.product(range(3), ((1, 1), (2, 2), (3, 0))):
            self.assertEqual(apply_relation(register, relation), (register + delta) % 3)

    def test_pivotal_fact(self):
        """Chapter 10: solve again without one fact. Only facts of the chosen path change this answer."""
        edges, source, pair, bounds = parse_raw(BASE)
        limits = dict(max_hops=40, mass_floor=0.5, deficit_ceiling=1.0, margin=0.2)
        full = reference_solve(edges, source, pair, bounds, **limits)
        self.assertEqual((full["answer"], full["costs"]), (1, [48.0, 44.0]))
        pivotal = {(e.source, e.target) for e in edges
                   if reference_solve([f for f in edges if f is not e], source, pair, bounds, **limits)["answer"] != 1}
        self.assertEqual(pivotal, {("node_117", "node_320"), ("node_320", "node_173"), ("node_173", "node_3"),
                                   ("node_3", "node_0")})

    def test_worked_example_and_the_infeasible_shortcut(self):
        """Chapter 8: a cheap but degraded shortcut to candidate_b makes the original rule and the path rule differ."""
        edges, source, pair, bounds = parse_raw(BASE)
        self.assertEqual(self.brute(edges, source, pair, bounds), (1, [48.0, 44.0]))
        self.assertEqual(self.brute(*parse_raw(edit_fact(BASE, 4, relation="keeps"))), (0, [48.0, INF]))
        keeps, shifts = A3[0], A3[2]
        edges = [Edge("S", "X", keeps, 11), Edge("X", "B", shifts, 11), Edge("S", "Y", shifts, 5, 0.25, 2),
                 Edge("Y", "B", keeps, 5), Edge("S", "A", shifts, 16)]
        answer, cost = self.brute(edges, "S", ("A", "B"), (shifts, shifts))
        self.assertEqual((answer, cost), (0, [16.0, 22.0]))
        self.assertEqual(decoupled_recursion(edges, "S", ("A", "B"), (shifts, shifts)), 1)
        self.assertEqual(self.original(edges, "S", ("A", "B"), (2, 2)), (1, [16.0, 10.0]))

    @staticmethod
    def original(edges, source, pair, registers):
        names = sorted({n for e in edges for n in (e.source, e.target)})
        kind = {A3[1]: 1, A3[2]: 2, A3[0]: 3}
        at = lambda values: torch.tensor([[names.index(v) for v in values]])
        number = lambda key: torch.tensor([[float(getattr(e, key)) for e in edges]])
        out = native_solver.hard_min_plus_typed_boundary_solve(
            event_source=at([e.source for e in edges]), event_target=at([e.target for e in edges]),
            event_relation=torch.tensor([[kind[e.relation] for e in edges]]), event_action=number("action"),
            event_transmission=number("transmission"), event_boundary_deficit=number("deficit"),
            event_terminal_mass=number("terminal"), event_admissible=torch.ones(1, len(edges), dtype=torch.bool),
            source=torch.tensor([names.index(source)]), candidates=at(pair), boundaries=torch.tensor([list(registers)]),
            token_count=len(names), max_hops=40, action_margin=0.2)
        return int(out.answer_ids[0]), out.candidate_action[0].tolist()

    def test_measured_fields_make_feasibility_a_filter(self):
        """After rounding, one degraded event breaks a path, so dropping such events first gives the same costs."""
        rng = random.Random(7)
        for _ in range(100):
            edges = [Edge(i, j, rng.choice(A3), rng.randint(1, 5), rng.choice((1.0, 1.0, 0.25)),
                          rng.choice((0, 0, 2)), rng.choice((1.0, 0.25)) if j in (5, 6) else 1.0)
                     for i in range(6) for j in range(i + 1, 7) if rng.random() < 0.6]
            bounds = (rng.choice(A3), rng.choice(A3))
            clean = [e for e in edges if e.transmission * e.terminal == 1 and e.deficit == 0]
            self.assertEqual(self.brute(edges, 0, (5, 6), bounds), self.brute(clean, 0, (5, 6), bounds))


class Training(unittest.TestCase):
    def test_schedules_and_floors(self):
        from ergt.a3.a3_train import lr_multiplier
        from ergt.a3.field_supervision_floor import SCALES, apply_field_floor
        from ergt.a3.training_support import apply_boundary_floor, teacher_weight_at
        for step in (1, 300, 301, 900, 901, 1350, 1800):
            self.assertAlmostEqual(teacher_weight_at(step, 1800), 1 if step <= 300 else (1800 - step) / 1500)
            want = 1 if step <= 900 else 0.1 + 0.45 * (1 + math.cos(math.pi * (step - 900) / 900))
            self.assertAlmostEqual(lr_multiplier("cosine_tail", step, 1800), want)
        parts = {name: torch.tensor(float(i + 1)) for i, name in enumerate((*SCALES, "boundary_loss",
                                                                              "boundary_token_loss"))}
        loss, parts = apply_boundary_floor(torch.tensor(1.0), parts, 0.2, 0.5)
        loss, parts = apply_field_floor(loss, parts, 0.2, 0.5)
        self.assertAlmostEqual(float(loss), 1 + 0.3 * ((5 + 6) / 6 + 1 / 6 + 2 * 2 / 5 + 2 * 3 / 5 + 2 * 4), places=5)

    def test_total_loss_is_the_written_sum(self):
        from ergt.a3.a3_training_input import convert_row
        from ergt.a3.prototype_benchmark import make_a3_group
        from ergt.core.matched_data import collate_matched_topology_examples
        rows = make_a3_group(random.Random(8), 2, "payload", "two_corridors", "handbook:0")[:2]
        examples = tuple(convert_row({**row, "split": "train"}) for row in rows)
        tokenizer = TrainOnlyTokenizer.fit([e.base for e in examples], hash_bucket_count=16)
        config = ERGT43Config(vocab_size=tokenizer.vocab_size, max_tokens=768, hidden_dim=16, psi_rank=8, max_hops=4,
                              raw_input_contract=RawTokenInputContract.from_tokenizer(tokenizer))
        torch.manual_seed(9)
        model = build_model(config, "kernel_identity")
        batch = collate_matched_topology_examples(examples, tokenizer)
        t, a = 0.7, 1.0
        total, p = native_solver.native_geometric_training_loss(model(**batch.model_inputs()), batch, config=config,
                                                               teacher_weight=t, answer_weight=a)
        g = lambda name: float(p[name])
        structured = sum(map(g, ("entity_loss", "question_loss", "relation_loss", "event_relation_loss",
                                 "event_source_loss", "event_target_loss", "source_loss", "candidate_loss",
                                 "question_anchor_loss", "boundary_loss", "boundary_token_loss",
                                 "geometry_edge_loss"))) / 12
        fields = sum(map(g, ("physical_action_loss", "physical_cone_loss", "physical_transmission_loss",
                             "physical_boundary_deficit_loss", "physical_terminal_mass_loss"))) / 5
        binding = sum(map(g, ("physical_effective_action_loss", "event_world_availability_loss",
                              "event_chain_coverage_loss", "event_chain_binding_loss",
                              "multiscale_chain_support_loss"))) / 5
        geometry = sum(map(g, ("bulk_boundary_loss", "conservation_loss", "world_entropy_loss",
                               "role_routing_loss", "geometry_diversity_loss"))) / 5
        want = a * g("answer_loss") + 2 * t * (structured + fields + binding
                                              + g("registered_measurement_margin_loss")) + 0.5 * geometry
        self.assertAlmostEqual(float(total), want, places=3)


RULES = {("child", "child"): "grand", ("child", "sibling"): "child", ("sibling", "sibling"): "sibling",
         ("inv-child", "child"): "sibling", ("SO", "child"): "child", ("inv-child", "inv-child"): "inv-grand"}


class Composition(unittest.TestCase):
    def test_least_edge_closure(self):
        from ergt.nt3 import kinship
        rng, seen = random.Random(10), set()
        words = ("son", "daughter", "father", "mother", "brother", "sister", "husband", "wife")
        for _ in range(200):
            edges = [(a, b, rng.choice(words)) for a in range(5) for b in range(5) if a != b and rng.random() < 0.25]
            K = {(a, b, w): 1 for a, b, w in edges}
            while True:                                # synchronous relaxation of the handbook equation
                new = dict(K)
                for (a, b, r), (b2, c, s) in itertools.product(K, repeat=2):
                    kind = RULES.get((kinship.LEXICON[r][0], kinship.LEXICON[s][0]))
                    if b != b2 or a == c or kind is None:
                        continue
                    u = kinship.WORD_OF[kind, kinship.LEXICON[s][1]]
                    new[a, c, u] = min(new.get((a, c, u), 10 ** 9), K[a, b, r] + K[b, c, s])
                if new == K:
                    break
                K = new
            for head, tail in ((0, 4), (1, 3)):
                found = {w: v for (a, b, w), v in K.items() if (a, b) == (head, tail)}
                best = min(found.values()) if found else None
                win = [w for w, v in found.items() if v == best]
                want = ("no_path", None) if not found else (("tie", None) if len(win) > 1 else ("answered", win[0]))
                got = kinship.solve(edges, head, tail, RULES)
                self.assertEqual((got["status"], got["answer"], got["cost"]), (*want, best))
                seen.add(want[0])
        self.assertEqual(seen, {"no_path", "tie", "answered"})

    def test_pair_score_of_the_anchor_reader(self):
        from ergt.nt3.model import READERS
        from ergt.nt3 import data
        from ergt.nt3.reader import make_story
        text = "[Ava] took her brother [Ben] to school . [Ben] saw [Cid] ."
        story = make_story(text, {"Ava": "female", "Ben": "male", "Cid": "male"}, ("Ava", "Cid"))
        batch = data.collate([story], data.Vocabulary(["took", "brother"]))
        torch.manual_seed(11)
        reader = READERS["anchor"](8).double().eval()
        T = batch.token_ids.size(1)
        states = torch.randn(1, T, 8, dtype=torch.float64)
        caught = {}
        reader.pointer.register_forward_hook(lambda m, i, o: caught.update(pointer=o))
        with torch.no_grad():
            logits, anchors = reader(states, batch, return_anchors=True)
            z = reader.relation(states)[0].view(T, 2, -1).tolist()
        who, M = batch.mention_entities[0].tolist(), batch.mention_entities.size(1)
        raw = caught["pointer"][0].view(T, M, 2, 2).tolist()

        def person(i, k, end, p):
            top = [math.exp(raw[i][m][k][end]) for m in range(M)]
            return math.log(sum(v for m, v in enumerate(top) if who[m] == p) / sum(top))

        for a, b, r in itertools.product(range(3), range(3), (0, 7, 19)):
            score = {(i, k): z[i][k][r] + person(i, k, 0, a) + person(i, k, 1, b) for i in range(T) for k in (0, 1)}
            best = max(score, key=score.get)
            self.assertAlmostEqual(float(logits[0, a, b, r + 1]), score[best], places=9)
            self.assertEqual(int(anchors[0, a, b, r]), best[0])
            self.assertEqual(float(logits[0, a, b, 0]), 0)


class Persistence(unittest.TestCase):
    def test_ledger_mean_and_withdrawal(self):
        sys.path.insert(0, str(ROOT / "experiments" / "persistent_geometry" / "modules"))
        try:
            from field_memory import ScopedLedger
        finally:
            sys.path.pop(0)
        key = ("scope", 1, "a", "b")
        ledger = ScopedLedger()
        ledger.replace("first", {key: (0.5, 1.0)})
        ledger.replace("second", {key: (0.9, 0.5)})
        ledger.replace("second", {key: (0.9, 0.5)})            # a repeat of one lineage is not new evidence
        self.assertAlmostEqual(ledger.estimate(key), (0.5 * 1 + 0.9 * 0.5) / 1.5)
        ledger.retract("second")
        self.assertEqual(ledger.estimate(key), 0.5)


if __name__ == "__main__":
    unittest.main()
