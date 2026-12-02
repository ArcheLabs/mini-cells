# Native MoM SDK 0.1 implementation report

| Component | Prior behavior | Candidate behavior |
| --- | --- | --- |
| Public imports | Root namespace lazily exposed Native MoM | Same imports and distinct HybridCLM API |
| Public open | Registry used recurrent-only creation by default | Full-State v2 creation, compatible v1 read-only, registered checkpoint integrity |
| Query | Forward pass used temporary states | Default input-state updates with a transaction, optional read-only and explicit base |
| Selection | Public path scored Cells individually. Historical MVP used its own calibration. | Joint Shared Read Output Norm, default Top-K, identity-scoped calibration |
| Persistence | Single-Cell replacement and transactional collection imports | Staged multi-Cell query updates, rollback and recovery with the same archive schema |
| Output | Text, ranking and legacy diagnostics | Revisions, hashes, actual commits, token IDs and EOS versus budget |
| Distribution | Root mini-cells 0.2.0a1 and a development app package | Native API 0.1 candidate in root mini-cells 0.2.0a2 |

Existing model registry, recurrent kernels, cache schema and Hierarchical
Equal Fusion are reused. The 1.3B FP16 T4 path uses the existing corrected
recurrent profile. The 340M default retains its upstream execution profile and
checks its own pinned model and tokenizer files. Existing public development
entrances keep their historical defaults.

The public query consumes raw user text and the answer cue as separate token
streams. Only the input snapshot enters the registry. Read-only and stateful
queries share prefill and decode semantics. User-facing routing uses joint Shared
Read Output Norm. Thresholds fitted to the historical Residual scorer are
incompatible with the public Shared Norm calibration.
