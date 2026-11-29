# MINICELLS-MULTICELL-GENERALIZATION-001

Does a Shared Read Output Norm selector calibrated on one synthetic domain transfer to unseen facts and query formulations, and how does its QA compare with reading all Cells or selecting the correct set?

## Frozen design

- MoM 1.3B FP16 on one Tesla T4, Full-State Cells, native joint reading and pre-normalization Hierarchical Equal fusion.
- Each group has five Cells. One links the target to an intermediate key and contains a direct attribute. A second maps that key to the answer. Three distractors cover a competing subject, a nearby key, and a different attribute of the target. The direct query needs one Cell. The two-hop query needs both links. Randomize the target subject suffix and the target key suffix independently within each fact group.
- Development uses field stations and relays, seeds 438311, 438523 and 438701, 24 fact groups and 48 queries. Canonical SHA-256 `ff348a4a3e8587f59b7b61567b74d75c18980ce79ba2aa2508a7c34355600656`.
- Holdout uses museum objects and cabinets, seeds 629281, 629467 and 629719, 36 fact groups and 72 queries. Canonical SHA-256 `54b4ba19c79e19c35c33e6c10e781393e5bd5dc46d47bc626e12b90b3a964a70`.
- The sets use distinct facts, entity namespaces, question templates and answer color vocabularies. Four candidates per query must be one token each under the pinned tokenizer. The historical 340M dataset does not enter either split.
- Rank each query once using the Shared read norm of the five Cells in the same joint forward. The automatic lane takes at most two ranked Cells. It takes the second when its relative score gap from the first is at or below a single threshold chosen for exact Cell-set accuracy on development rows. Ties between thresholds prefer the smaller threshold. Save the policy before evaluating the holdout. The holdout gets one evaluation pass. There is no abstention lane or residual comparison.

## QA and interpretation

All lanes start from the same committed Cell revisions and use fresh working caches. Full Read uses all five Cells. Oracle uses the labeled necessary Cells. Automatic uses the frozen rule. Each lane measures candidate Log Probability, strict gold Top-1 and gold-vs-best-distractor margin with separate caches for each candidate, plus greedy free generation with a 16-Token budget and normalized Exact Match.

Report Recall@1, Recall@2, Full Coverage@2, exact Cell-set selection and count accuracy, and the two QA metrics. Report overall, single-Cell and dual-Cell results and per-seed summaries. Oracle − Full Read, Automatic − Oracle and Automatic − Full Read use paired 2,000-replicate fact-group bootstrap intervals, stratified by seed. The engineering decision certifies execution and coverage. Quality conclusions use the observed estimates and intervals. This is a frozen synthetic holdout within the development program.

Run `kaggle_multicell_generalization.py` on one Tesla T4 with Internet and the existing `GITHUB_TOKEN`. It automatically runs CPU and tokenizer preflight, freezes the development selector, evaluates the holdout once and returns the complete receipts on an independent GitHub branch.
