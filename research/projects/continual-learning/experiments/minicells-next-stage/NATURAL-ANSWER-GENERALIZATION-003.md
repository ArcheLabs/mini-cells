# NAG003 · Native state and natural-language answering

NAG003 isolates the text answering capability of frozen MoM 1.3B, information carried by a committed native Cell, automatic Cell utilization, and actual EOS termination.

## Frozen design

- The historical replay uses all 84 NAG002 independent cases and verifies the published manifest and JSONL against the frozen generator. Each case also replays the original 12-token Base and Cell Oracle conditions.
- The independent holdout contains 84 cases across three new seeds, four question categories, and seven answer types. The committed JSONL and dataset manifest identify the generator, fixture bytes, and 24 deterministically selected restart cases.
- Base and Text Oracle run before Cell creation. Text Oracle uses the existing native empty-cache execution with explicit token IDs for the context template. Its candidate scorer uses that same empty-cache path and exact prompt token IDs.
- Cell Oracle explicitly reads the only Cell. Cell Auto uses the default SDK selector. Candidate scoring pins the exact Cell selection from the corresponding generation. A case writes its original fact text once with chunk size 32 and resume disabled.
- Greedy generation uses 96 tokens. Any capped result is rerun from the same committed state with budget 192. The actual emitted EOS, exact prefix, selection, and budget exhaustion are recorded. The 192-token run is diagnostic. No EOS is synthesized.
- After the process that wrote a shard's Cells exits, a second Python process imports each selected Bundle with the same model and repeats all four lanes. Restore and continuation are reported separately from the primary panels.
- Generation and candidate scoring are interpreted separately. The deterministic first-answer extractor rejects question-only output and negated responses, records the extracted label, and marks later turns and repeated or additional content independently.
- All contrasts use 2,000 seed-stratified paired group bootstrap replicates, seed 1340923. The primary endpoint is extracted-answer correctness on the independent holdout. Cell versus Text Oracle and Auto versus Cell Oracle use a -10 percentage point non-inferiority margin. Text Oracle requires at least 80% extraction and a bootstrap lower bound of 70%. Cell Oracle must improve over Base and meet the Text Oracle non-inferiority gate. Auto additionally requires a calibrated selector and at least 90% correct Cell selection.
- Generation control requires at least 90% clean EOS among correct answers and fewer than 10% question echoes and repeated outputs. The denominators and all unconditional generation rates are reported.
- Raw mismatches remain in the evidence. A mismatched 96/192 prefix or corresponding selection prevents an engineering PASS. Restart divergence remains an independent finding.

## Kaggle execution

Run the published Kaggle entry as a Python script with Tesla T4, Internet enabled and the existing GITHUB_TOKEN secret. It verifies the frozen source and both launcher hashes. The Kaggle script version is archived when available. Every attempt also has its own recorded run and source identity.

The frozen panels are partitioned into eight disjoint shards by fixture order. Each cloud session runs as many complete shards as fit its time budget and immediately publishes each verified shard. If the log prints NAG003_RESUME_REQUIRED, Save & Run the same entry again. The launcher discovers already verified shards from GitHub and continues with the next missing shard. Launch sequentially to avoid duplicate shard publications. The final publication checks hash, identity and exact panel membership before producing one root-cause report. No model state or weights are added to the artifact publication.

The final artifact retains per-case and per-lane prompts, token traces, candidate probabilities, state fingerprints, selection and termination records. It also includes the 12-token archive replay, category and answer-type contrasts, independent restart results, and engineering and scientific decisions.

## Scope

The pinned MoM 1.3B model, tokenizer, native Cell write/read and SDK are reused with their frozen implementation. The experiment trains no model and introduces no selector calibration, router or bridge.
