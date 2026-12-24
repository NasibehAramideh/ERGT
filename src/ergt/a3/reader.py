"""Stable entry point for A3 inference: raw text and a checkpoint in, events and a decision out.

    reader = A3Reader.from_checkpoint("checkpoint.pt")
    reading = reader.read(raw_text)
    reading.answer, reading.events, reading.to_dict()

The text is encoded token by token and only the token ids and the mask reach the
model. No label, parsed graph or training row is needed. The vocabulary comes
from the checkpoint.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch

from ..core.data_schema import RELATION_NAMES, RELATION_SURFACES, TrainOnlyTokenizer
from ..core.matched_data import raw_token_fingerprint_id
from .a3_decision_rules import decide_both
from .a3_train import make_config
from .eval_checkpoint_rules import abstain_cause
from .kernels import FAMILY, build_model
from .replay import ANSWERS, replay

SCHEMA = "ergt.a3.reading/1"
HASH_BUCKETS = 128
QUESTION = ("query", "source", None, "candidate_a", None, "boundary_a", None, "candidate_b", None, "boundary_b", None)


class UnsupportedInputError(ValueError):
    """The text is not an A3 problem. This reader does not read code or free text."""


@dataclass(frozen=True)
class A3Reading:
    record: dict

    @property
    def answer(self) -> str:
        return self.record["decision"]["answer"]

    @property
    def abstained(self) -> bool:
        return self.answer == "abstain"

    @property
    def events(self) -> list[dict]:
        """Admitted events: the facts the decision was made from."""
        return [event for event in self.record["events"] if event["admitted"]]

    def replay(self) -> dict:
        return replay(self.record)

    def to_dict(self) -> dict:
        return self.record


def check_format(tokens: list[str], max_tokens: int) -> None:
    """Outer frame only (header, facts of nine tokens, question). The result is not given to the model."""
    if len(tokens) > max_tokens:
        raise UnsupportedInputError(f"{len(tokens)} tokens; the limit is {max_tokens}")
    if not tokens or tokens[0] != "nodes" or ";" not in tokens or "query" not in tokens:
        raise UnsupportedInputError("not an A3 problem: expected 'nodes ... ; facts ... query ...'")
    header, question = tokens.index(";"), tokens.index("query")
    if tokens[header + 1:header + 2] != ["facts"] or question < header + 2 or (question - header - 2) % 9:
        raise UnsupportedInputError("facts must follow the header, nine tokens each")
    tail = tokens[question:]
    if len(tail) < len(QUESTION) or any(want is not None and got != want for got, want in zip(tail, QUESTION)):
        raise UnsupportedInputError("the question does not have the A3 form")


class A3Reader:
    def __init__(self, model, tokenizer: TrainOnlyTokenizer, variant: str, seed: int, checkpoint_sha256: str) -> None:
        self.model, self.tokenizer, self.variant = model, tokenizer, variant
        self.seed, self.checkpoint_sha256 = seed, checkpoint_sha256
        self.device = next(model.parameters()).device

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cpu") -> "A3Reader":
        path = Path(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        tokenizer = TrainOnlyTokenizer(token_to_id=state["token_to_id"], hash_bucket_count=HASH_BUCKETS)
        variant = state.get("variant", "ergt")
        model = build_model(make_config(tokenizer), variant)
        model.load_state_dict(state["model"], strict=True)
        model.to(device).eval().requires_grad_(False)
        return cls(model, tokenizer, variant, int(state["seed"]), hashlib.sha256(path.read_bytes()).hexdigest())

    def forward(self, raw_text: str) -> dict[str, torch.Tensor]:
        """Every tensor the model returns for one text (batch of one, no padding)."""
        tokens = raw_text.split()
        check_format(tokens, self.model.config.max_tokens)
        ids = torch.tensor([[raw_token_fingerprint_id(token) for token in tokens]], dtype=torch.int64, device=self.device)
        with torch.inference_mode():
            return self.model(raw_token_ids=ids, valid_token_mask=torch.ones_like(ids, dtype=torch.bool))

    def read(self, raw_text: str) -> A3Reading:
        return self.describe(raw_text.split(), self.forward(raw_text))

    def describe(self, tokens: list[str], out: dict[str, torch.Tensor]) -> A3Reading:
        config = self.model.config
        with torch.inference_mode():
            decided = decide_both(out, config)
        token = lambda position: {"position": int(position), "token": tokens[int(position)]}
        presence = out["event_presence"][0]
        relation = torch.cat(((1.0 - presence).unsqueeze(-1), out["event_relation_probability"][0]), dim=-1).argmax(-1)
        role = bool(torch.as_tensor(out["role_contract_complete"]).bool().all())
        events = []
        for slot in torch.where(out["event_valid_mask"][0].bool() & (relation > 0)
                                & (presence >= config.event_presence_floor))[0].tolist():
            checks = {"world_gate_open": bool(out["event_world_gate"][0, slot] > 0),
                      "cone_open": bool(out["event_cone"][0, slot] >= 0.5), "role_contract_complete": role}
            kind = int(relation[slot])
            events.append({
                "event_id": slot, "anchor": token(out["selected_event_indices"][0, slot]),
                "source": token(out["event_source_index"][0, slot]), "target": token(out["event_target_index"][0, slot]),
                "relation": {"id": kind, "name": RELATION_NAMES[kind], "surface": RELATION_SURFACES[kind]},
                "presence": float(presence[slot]), "admitted": all(checks.values()), "admission_checks": checks,
                "action": float(out["event_hard_action"][0, slot]),
                "action_unrounded": float(out["event_local_action"][0, slot]),
                "transmission": float(out["event_measured_transmission_pair"][0, slot]),
                "deficit": float(out["event_measured_boundary_deficit_pair"][0, slot]),
                "terminal": float(out["event_measured_terminal_mass_pair"][0, slot]),
            })
        costs = decided.path_candidate_valid_action[0]
        answer = decided.path_consistent[0]
        return A3Reading({
            "schema": SCHEMA,
            "model": {"family": FAMILY.get(self.variant, self.variant), "stored_variant": self.variant,
                      "seed": self.seed, "checkpoint_sha256": self.checkpoint_sha256},
            "status": {"events": "predicted", "question": "predicted", "decision": "computed_from_predicted_events",
                       "verified": False},
            "question": {"source": token(out["source_logits"][0].argmax(-1)),
                         "candidates": [token(p) for p in out["candidate_logits"][0].argmax(-1).tolist()],
                         "boundary_states": out["boundary_logits"][0].argmax(-1).tolist()},
            "events": events,
            "solver": {"rule": "path_consistent", "max_hops": config.max_hops, "action_margin": config.action_margin,
                       "terminal_mass_floor": config.terminal_mass_floor,
                       "boundary_deficit_ceiling": config.boundary_deficit_ceiling},
            "decision": {"answer": ANSWERS[answer], "candidate_costs": list(costs),
                         "abstain_cause": abstain_cause(answer, tuple(c is not None for c in costs), costs,
                                                        config.action_margin) or None,
                         "path_witness": None},
            "unavailable": ["decision.path_witness"],
        })
