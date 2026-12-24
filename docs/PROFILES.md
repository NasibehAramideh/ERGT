# Performance profiles

A profile changes how a reading is computed. It must not change the reading. The default is `REFERENCE`.

```python
from ergt import profiles
record, profile = profiles.read(reader, "a3_problem_text", (text,), "OPTIMIZED")
record, profile = profiles.read(reader, "kinship_text", (story, genders, question), "OPTIMIZED")
```

| Profile | A3 (`a3_problem_text`) | NT3 (`kinship_text`) |
| --- | --- | --- |
| `REFERENCE` | The reader, unchanged | The reader, unchanged |
| `OPTIMIZED` | Frontier closure | Reference, reason `no_closure_on_nt3_path` |
| `DIAGNOSTIC` | Runs both, compares every output and the record byte for byte, returns the reference. About twice the work, and both sets of outputs are in memory | Reference, reason `no_closure_on_nt3_path` |
| `INCREMENTAL`, `EXPERIMENTAL` | Reference, reason `not_in_this_build` | The same |

## Profile record

Exactly these keys:

| Key | Meaning |
| --- | --- |
| `requested` | The name that was asked for |
| `used` | The path that gave the answer. After a mismatch or a failure it is `REFERENCE` |
| `reason` | `requested`, `outputs_equal`, `no_closure_on_nt3_path`, `not_in_this_build`, `optimized_path_failed` or `diagnostic_mismatch` |
| `fallback` | `true` if the requested path failed, disagreed or is not in this build. `false` for NT3, where there is nothing to replace. To ask only "did I get what I requested", compare `used` with `requested` |
| `error_type` | Class name of the failure, or `null`. A disagreement is `DiagnosticMismatch` |
| `threads` | PyTorch threads during the reading |
| `closure_calls` | Calls of the optimized closure, counted by a wrapper around it. A call that failed counts. Always 0 under `REFERENCE` |
| `closure_function` | Name of the optimized function that was called, or `null` |
| `steps_executed` | Steps of the completed optimized calls, or `null` |

## Failures

- An exception, a NaN or an infinity on the optimized path makes the reference read the input again. A warning is logged on `ergt.profiles`.
- If the swap is in place but the optimized closure is never called, that is a failure too (`ClosureNotObserved`).
- A `DIAGNOSTIC` mismatch is logged as an error with the names of the outputs that differ.
- An input that the reference refuses raises the reference's own exception under every profile. No record is returned.
- An unknown profile or task name raises `ValueError`.
- If other code has replaced the closure, no A3 reading starts (`ReferenceNotInstalled`).

The closure is swapped in a module global. Readings made through `ergt.profiles` wait for each other. Direct calls of a reader from another thread are not protected.

`tests/test_profiles.py` checks that every source file of commit `2a1b6fc` is unchanged.
