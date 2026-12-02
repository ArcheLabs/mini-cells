# MCE001 Cell Portability and Capability

## Fixed comparison

MCE001 compares six paths at 96 greedy tokens with the pinned MoM 1.3B model, tokenizer, native runtime and existing Cell SDK. BASE and TEXT-ORACLE read no Cell. TEXT-ORACLE receives the exact source fact. CELL-ORACLE reads the single bank containing all facts. CELL-RESTORED imports that bank in a fresh Python process and receives only the new question. The explicit and automatic dual-Cell lanes use the same two disjoint fact banks. Auto uses the existing NativeRetrieval Shared Norm one-hop policy with max_cells=2. It selects at most one Cell, performs no external search, and needs no fitted threshold or calibration.

FAST uses 16 development facts and questions with 8 true restart queries. FULL uses 24 independent synthetic facts, 84 questions, 48 restart queries and the same 48-question balanced two-Cell subset. FAST and FULL have separate committed fixture JSONL files, seeds and manifests. The fixed prompts and tokenizer candidate boundary are verified before measuring. A first group of eight balanced cases runs with all six lanes and gives real timed estimates for FAST or FULL. Those cases count once toward the corresponding run. Exceeding the projected budget archives an incomplete run and leaves its checkpoint available.

## Kaggle

Use the mode's published entry with GPU T4 x2, Internet and GITHUB_TOKEN. Each process sees one T4 and loads one model. The timing and production stages each start fresh processes for restoration. Keep the original output if interrupted. To continue, mount that Saved Output and set RESUME_DIR in the same launcher to the mounted mce001_checkpoint directory. The launcher validates the source, mode, dataset and frozen addressing configuration before copying the checkpoint. Each case/phase commits a single atomic record. The GPU phases skip these completed records, and the aggregate rejects missing or extra observations.

Each run publishes immutable JSONL, separate per-lane outputs, paired statistics, state fingerprints, runtime limitations, and project logs. Cell archives remain in Kaggle output for continuation. GitHub publication stages files outside the ignored results directory and verifies the remote paths and SHA-256 digests. The archive receipt prints total publication duration.

## Evaluation and human review

Inference keeps the frozen automated scores and raw outputs. The automated first-answer extractor handles leading Markdown, records contradictions and multiple candidates, and tracks continuation, question echo, repetition and EOS separately. A fixed review queue includes all records containing the gold answer that the extractor rejected and a seeded random sample of at least 10 percent of the other observations. The reviewer judges the answer, not the item label, and saves one JSON object per line with key, reviewer, category, correct and reason. Available categories are correct_single, correct_then_continued, multiple_candidates, contradictory_answers, wrong_answer, no_answer and extractor_miss.

Run CPU audit aggregation from a verified extracted publication directory with:

    python mce001.py audited-output --mode full --audit-results downloaded-results --review human-review.jsonl

The audit uses the same deterministic queue and keeps automated and audited results separately. FULL scientific gates remain PENDING_HUMAN_REVIEW until all required entries are vetted. The bootstrap resamples whole facts so repeated phrasings do not count as independent evidence. The report records paired gain versus BASE, the TEXT-ORACLE reference, independent portability, and automatic routing, conditional answer accuracy and end-to-end accuracy separately. EOS is diagnostic. Restore comparison uses state hash, output tokens and candidate probabilities. No old inference cache or dialogue is carried into the restored query.
