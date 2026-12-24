"""Stable entry point for NT3 inference: a kinship story and a question in, relations and an answer out.

    reader = NT3Reader.from_checkpoint("checkpoint.pt")
    reading = reader.read("[Ava] took her brother [Ben] to school.", {"Ava": "female", "Ben": "male"}, ("Ava", "Ben"))

Names are written in square brackets. Their genders are an input, as in training.
A checkpoint with pretrained word vectors needs the vector table under
<ERGT_HOME>/nt3/data/word_vectors/.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import torch

from . import data, kinship
from .model import ERGT_MODELS, build_model

SCHEMA = "ergt.nt3.reading/1"
FAMILY = {"ergt_identity": "ERGT", "ergt": "ERGT + neighbour transport",
          "ergt_identity_noedge": "ERGT, reader without edge weights"}


class UnsupportedInputError(ValueError):
    """The input is not a kinship story with bracketed names. This reader does not read code."""


def make_story(text: str, genders: Mapping[str, str], query: tuple[str, str], story_id: str = "story") -> data.Story:
    names = tuple(genders)
    if len(names) < 2 or any(value not in ("male", "female") for value in genders.values()):
        raise UnsupportedInputError("give at least two persons, each 'male' or 'female'")
    if query[0] not in genders or query[1] not in genders or query[0] == query[1]:
        raise UnsupportedInputError("the question must name two different persons of the story")
    tokens, positions, entities = [], [], []
    for raw in data.TOKEN_PATTERN.findall(text):
        if raw.startswith("[") and raw.endswith("]"):
            if raw[1:-1] not in genders:
                raise UnsupportedInputError(f"{raw} has no gender entry")
            positions.append(len(tokens))
            entities.append(names.index(raw[1:-1]))
            tokens.append(raw)
        else:
            tokens.append(raw.lower())
    if set(entities) != set(range(len(names))):
        raise UnsupportedInputError("every person must be mentioned in the story as [Name]")
    if len(tokens) > 1024:
        raise UnsupportedInputError(f"{len(tokens)} tokens; the limit is 1024")
    # `target` is a label slot of the batch format. The model does not receive it.
    return data.Story(story_id=story_id, hops=0, tokens=tuple(tokens), names=names, genders=tuple(genders.values()),
                      mention_positions=tuple(positions), mention_entities=tuple(entities), edges=(),
                      query=(names.index(query[0]), names.index(query[1])), target=kinship.WORDS[0])


class NT3Reader:
    def __init__(self, model, vocabulary, rules, name: str, seed: int, checkpoint_sha256: str) -> None:
        self.model, self.vocabulary, self.rules = model, vocabulary, rules
        self.name, self.seed, self.checkpoint_sha256 = name, seed, checkpoint_sha256
        self.device = next(model.parameters()).device

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cpu") -> "NT3Reader":
        path = Path(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["model_name"] not in ERGT_MODELS:
            raise ValueError(f"{state['model_name']} is a comparison model, not an ERGT reader")
        vocabulary = data.Vocabulary(state["vocabulary"][len(data.SPECIALS):])
        model = build_model(state["model_name"], len(vocabulary), symbols=vocabulary.symbols, **state["options"])
        model.load_state_dict(state["model"])
        rules = {(first, second): result for first, second, result in state["type_rules"]}
        return cls(model.to(device).eval().requires_grad_(False), vocabulary, rules, state["model_name"],
                   int(state["seed"]), hashlib.sha256(path.read_bytes()).hexdigest())

    def read(self, text: str, genders: Mapping[str, str], query: tuple[str, str], story_id: str = "story") -> dict:
        story = make_story(text, genders, query, story_id)
        with torch.inference_mode():
            out = self.model(data.collate([story], self.vocabulary).to(self.device))
        people = len(story.names)
        logits = out["pair_logits"][0, :people, :people]
        table = logits.argmax(-1)
        events, edges = [], []
        for a in range(people):
            for b in range(people):
                kind = int(table[a, b])
                if a == b or kind == 0:
                    continue
                word = kinship.WORDS[kind - 1]
                edges.append((a, b, word))
                anchor = None
                if "anchor_tokens" in out:
                    position = int(out["anchor_tokens"][0, a, b, kind - 1])
                    anchor = {"position": position, "token": story.tokens[position]}
                events.append({"event_id": len(events), "source": story.names[a], "target": story.names[b],
                               "relation": word, "score_margin": float(logits[a, b, kind] - logits[a, b, 0]),
                               "anchor": anchor, "cost": 1})
        solved = kinship.solve(edges, story.query[0], story.query[1], self.rules)
        return {"schema": SCHEMA,
                "model": {"family": FAMILY.get(self.name, self.name), "stored_variant": self.name, "seed": self.seed,
                          "checkpoint_sha256": self.checkpoint_sha256},
                "status": {"events": "predicted", "question": "given", "decision": "computed_from_predicted_events",
                           "verified": False},
                "question": {"head": query[0], "tail": query[1]}, "events": events,
                "decision": {"answer": solved["answer"], "status": solved["status"], "cost": solved["cost"],
                             "path_witness": None},
                "unavailable": ["decision.path_witness", "events.admissibility"]}
