# MoM 1.3B matched Cell scoring

Question: does Shared Read Output Norm rank the relevant Cells better than Routed Relative Residual on the frozen MoM 1.3B backbone under the restored joint execution path?

## Workload and controls

Reuse the exact [historical MOM-MULTICELL-RESIDUAL-001 fixture](https://github.com/ArcheLabs/mini-cells/blob/2a5ffb6821060cb5894287dedb9be45e77c3f0eb/artifacts/experiments/mom-multicell-residual-001-9faa43648f9a/experiment/dataset.json). The manifest SHA-256 is `b213b124db800572caaf37809f615a0a39cd6c08ddbdb3ecfddce38837429592`. Run one historical Smoke group, then all 24 Pilot and 72 Expansion groups. The scored replay has 96 fact groups over seeds 731, 1907 and 3001, 384 answerable and 96 no-answer queries. Each group uses four fact Cells, one unrelated Cell and one empty Cell. Write the same text in 32-Token chunks. Preserve the exact query text, and use the pinned 1.3B tokenizer without added special tokens.

One joint prefill per query produces both channels from native Top-2 inputs and the unnormalized Shared Bank read. Both measurements share query tokens, checkpoint, temporary caches, hidden trajectory and Hierarchical Equal fusion before `o_norm` and `o_proj`. Query work caches start from cloned Full-State recurrence with a fresh cursor and convolution boundary. Persisted state hashes are compared before and after each group. The empty Cell is present in the read and ranking, as in the historical reference.

## Analysis

- Primary endpoints are within-query pairwise accuracy and pooled AUROC. Tie comparisons receive half credit. No-answer rows supply only negative Cell labels for pooled AUROC. Within-query pairwise accuracy excludes these rows.
- Report Recall@1, mean Recall@2, Full Coverage@2, MRR and relevance-stratified score ranges, including per seed and query type.
- Use Shared minus Routed deltas with a paired 2,000-replicate percentile bootstrap over fact groups, stratified by seed. Bounds above zero for both primary deltas indicate that Shared's historical advantage reproduced directionally on this replay. A negative upper bound on both supports Routed on this replay. A negative upper bound on either excludes the prespecified joint Shared advantage. Other results remain inconclusive.
- Published 340M scores are a reference, with Shared AUROC 0.82334 and Pairwise 0.9760, and Routed AUROC 0.76957 and Pairwise 0.85145. Differences between checkpoints also include tokenizer and runtime profile. The matched comparison isolates score choice within the 1.3B execution.
- This is a development replay of an already observed fixture. Report abstention, cardinality and answer generation as not evaluated. Leave the MVP default and calibrations in their current state.

Run [the Kaggle entry](kaggle_multicell_score_comparison.py) as a Python script on one Tesla T4 with Internet and the existing `GITHUB_TOKEN`. CPU checks and a GPU Smoke group precede the full comparison. The result branch contains `paired_scores.jsonl`, `metrics.json`, the frozen input and model identity, and the decision and report.
