# MINICELLS-NATURAL-ANSWER-GENERALIZATION-002

## Question

Can a frozen MoM 1.3B answer unseen natural-language questions correctly and stop at EOS when
its only Cell contains the relevant text? Evaluate candidate probability separately from generation.
The protocol involves one newly committed Cell per question and uses native reads.

## Frozen panels

| Panel | Cases | Purpose |
|---|---:|---|
| NNM001 development replay | 18 | Reuse the exact published single-Cell question, supported document, answer choices and inference setup. Compare the rerun to archived Oracle text and candidate scores. |
| NNM001 original holdout, single-Cell subset | 30 | Deterministically regenerate the full 30-group fixture from the pinned source and verify its published SHA-256 before retaining its single-Cell items. Retain the original questions and texts. |
| Independent natural-answer holdout | 84 | Three seeds and 84 distinct fact groups. Each seed crosses four question categories with seven answer types. |

The archived NNM001 fixture hash is
`4dee646860940953932fe06f31ab1186b4047df45da32f44909e7f91d2de0a24`.
The candidate scoring preflight verifies equal token counts within a case. The new panel
has SHA-256 `1f466783bd8cd6058a008ebee84877f95bd20f1997da8e13c3dc357d46ca85da`. It contains
21 cases each for Direct Recall, Paraphrase, Coreference and Implicit Understanding.
It covers people, organizations, dates/times, quantities, locations, programming languages
and events. The Cell document presents the relevant information and a plausible competing value.
No case or evaluation score is used for fitting or prompt selection. Dataset and archive hashes
are checked before evaluating either holdout.

## Four matched lanes

| Lane | Runtime call |
|---|---|
| A. No Memory | Explicit empty Cell list. |
| B. Oracle Single-Cell | Explicit selection of the sole committed Cell. |
| C. Current Runtime | Actual SDK default with no supplied Cell IDs or added selector calibration. Record selected-memory counts and fallback reasons. |
| D. Previous Runtime | Replay NNM001's actual explicit Oracle Single-Cell call against the same committed Cell. Verify that the imported SDK, current SDK Git tree and historical SDK Git tree contain identical executable bytes before using this procedure. |

B and D are paired re-executions of the same single-Cell computation when those identities agree.
The original NNM001 Automatic lane read from a multi-Cell candidate pool and has no comparable
counterpart in this experiment. The current runtime refers to the NNM001 project branch.
The main head observed for the audit, `32048a03fa297cd8ab481d34ed86f115de534169`, does not
contain the native MoM SDK path.
When the current SDK and historical SDK differ, the identity gate stops the experiment so a
separate historical runtime can be introduced with a matched state.

The four lanes use the same MoM revision, tokenizer, Full-State and inference configuration.
Use exactly the historical "Question: {question}\nAnswer:" format, greedy generation,
12 new tokens and 32-token write chunks. Generation diagnostics observe emitted token IDs
without altering logits or stopping. Record the raw text, EOS ID, terminal ID and termination reason.

## Outcomes

The primary outcome is a correct extracted answer, EOS, and no subsequent generated QA turn,
extra sentence or repeated/competing answer. Strict EM compares raw text literally. Normalized
EM case-folds and collapses punctuation and whitespace. Containment is boundary-matched across
the entire output. Extraction searches the first answer span for the first recognized
candidate and excludes a question span or a negated answer. This deterministic extraction is
an evaluation procedure. Candidate options and gold answers never enter generation.

Report all six generation diagnostics and the composite, separately from candidate Top-1,
gold log probability, margin and NLL. Report counts by panel, question category, answer type
and seed. Use 2,000 seed-stratified paired group bootstrap resamples with seed 1340923.

The independent-panel memory answering gate requires the lower endpoint of the paired 95%
interval for Oracle minus No Memory on the primary outcome to exceed zero. The product-path
gate applies the same rule to Current Runtime minus No Memory. Report both gates even when
one route falls back to no memory. Prompt/EOS ablation belongs to a separate experiment.
