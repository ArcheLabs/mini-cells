# Native MoM SDK 0.1 release checklist

| Gate | Candidate status |
| --- | --- |
| Public API, Cell lifecycle, update and isolation | CPU fixtures passed |
| Full-State v2 integrity, import and transaction recovery | CPU fixtures passed |
| Explicit addressing and automatic Top-K | CPU fixtures passed. Quality limitations documented. |
| Wheel and sdist, public imports and bundled licenses | Local candidate build checked |
| Installation on the declared CUDA stack with the mom extra | Passed on the recorded Kaggle T4 stack |
| Natural-language write, readback and cross-process restore with real weights | Native writes, state commits and restore passed. Answer quality remains below the release gate. |
| Actual free generation on matched prompts | Codex audit found fragmented or repetitive answers. Human sign-off pending. |
| Independent branch | Candidate only |
| Public release and tag | Blocked on generation quality and human approval |

Read the [implementation report](SDK_IMPLEMENTATION_REPORT.md),
[acceptance report](SDK_ACCEPTANCE_REPORT.md) and
[installation guide](installation.md).
