# Known limitations

MoM checkpoints are base language models. Answers may be incorrect, incomplete,
repetitive or budget-limited. Inspect finish_reason and the returned text.
The candidate requires a fresh real GPU generation review.

MCE-001 FULL observed 35/48 correct routes (72.9%, below its 90% target) on its
frozen research setup. It used a specific retrieval path. This SDK's uncalibrated
Top-K has no inherited accuracy estimate.

Each Cell is tied to a model, tokenizer and execution identity. Cross-process
continuation may show floating-point differences. Use the same stack and check
behavior on deployment hardware. The only GPU target for the 0.1 candidate
review is NVIDIA Tesla T4 FP16. Raw text is accepted directly. Convert other
file formats to text before writing.
