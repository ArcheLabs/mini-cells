# Troubleshooting

- ModelLoadError during open. Verify Linux, CUDA-enabled PyTorch, visible GPU,
  pinned dependency versions and the model and tokenizer snapshot identities.
- StorageBusyError. Close the runtime holding the registry lock or use an
  independent directory in the second process.
- CellStateIncompleteError. Use the v1 Cell read-only or create a v2 Cell and
  write the source text again.
- CellTransactionError. Close and reopen the registry if recovery is pending.
  Retain the entire registry directory during recovery.
- InvalidCellSelectionError. Provide unique Cell UUIDs, "auto", or an empty list.
- A reply ends with length. The maximum output budget was reached. Compare
  the text and finish_reason before presenting it as a complete answer.
