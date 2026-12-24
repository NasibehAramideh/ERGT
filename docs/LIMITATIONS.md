# Limitations and known failure modes

**Input scope.** `A3Reader` accepts the A3 grammar and `NT3Reader` accepts kinship stories with bracketed names and given genders. Other input raises `UnsupportedInputError`. Passing the format check does not mean the text is close to the training data.

**Supervision.** The event reader is trained with labelled facts: anchors, endpoints, relations and costs. Training from answer labels alone is not supported.

**Hand-set structure.** Event endpoints are the immediate neighbours of the anchor. Symbol identity is exact. The dyadic mesh and the assignment of worlds to roles are fixed. These are design choices, not structures that the model discovered.

**What the graph does.** On A3 the closed graph decides which facts are admitted. In ERGT + neighbour transport the edge weights also carry values in the field update, and in NT3 the relation reader uses them directly.

**Errors.** On branching graphs outside the training distribution, a misread transmission can produce a wrong answer instead of an abstention.

**Abstention.** Unsupported A3 rows have different cost tokens from supported ones, because of how the generator works. Correct abstention on those rows is therefore weak evidence of general abstention. Editing one fact of a supported problem is a better check.

**No path witness.** The solver returns costs and a choice. It does not return the winning path.

**Scores are not probabilities.** `presence` and `score_margin` are model scores and have not been calibrated.

**Cost.** Time and memory grow with the square of the length, because every token pair is measured. Restricting transport does not make ERGT cheaper, since the graph is still built. The frontier closure saves time but not memory, and the growth with length stays the same.

**Numerical reproducibility.** Identical bytes were checked only on one CPU and one PyTorch version. Other hardware or versions may differ in the last bits.
