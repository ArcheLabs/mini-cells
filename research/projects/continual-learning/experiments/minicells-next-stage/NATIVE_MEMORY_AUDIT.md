# Native Natural Memory runtime audit

## Audited source

The target baseline is the working tree equivalent of the AR002 launch branch at
`479ce22250197bd7a7dadecc8fe626e4073849e3`. The default branch head observed during
the audit was `32048a03fa297cd8ab481d34ed86f115de534169`. AR002 used source
`f4c2c919c1aa24a5b81f2717074caf76c422b673`, published results at
`ff41a035b8df780779ce633fe932b3eca920169d`, and recorded scriptVersionId
`375770044`. See its decision for the model, tokenizer, wheel and fixture fingerprints.

## Write, persistence and lifecycle

- SDK write delegates through CellManager and Cells to Tokenizer and the native step. The MVP
  begins each new document with a fresh convolution cache and cursor while carrying forward
  recurrent memory, then commits Full-State including the updated convolution cache and cursor.
- The registry serializes operations and checks expected revisions. File writes keep previous
  revisions and forks carry independent identities. Storage retains tensors and metadata.
  Write diagnostics and optional resume metadata include hashes rather than raw document text.
- Collection export/import transfers current committed Cell bundles. Historical revision archives
  live in the source registry. There is no public in-place Replace call. A fresh Cell provides
  replacement semantics and an independent identity.
- The historical MVP starts queries by restoring recurrent banks with a fresh convolution cache
  and cursor. Full-State remains the persisted authority. Continuation caches live only in the
  caller's read operation.

## Query, routing and fusion

- The MVP default in sdk.py, query.py and selection.py is calibrated routed relative residual.
  Without a matching calibration it uses the existing uncalibrated fallback. Preview's
  independent Shared Norm path differs from the MVP's joint trajectory.
- AR002 used the joint Shared Norm observation on FusionReader, sorted stable Cell IDs,
  and scored from independent working caches. The callback sees Shared Bank output.
  read_layer fuses routed and shared reads before o_norm and o_proj.
- AR001 RelationIndex matches known regex patterns in fact text to build a typed relay index.
  AR002 reuses it and reads gold annotations only for evaluation after selection.
  These code paths are experiment-only and are absent from the SDK selection implementation.
- backend.py has a separate legacy mixer. The MVP explicit answer path uses FusionReader's
  Hierarchical Equal configuration. Preserve it for both candidate scoring and generation.

## Implementation boundary

Add opt-in joint Shared Norm and latent two-hop methods. Preserve default selection, checkpoint
identity, storage format, native kernels and existing write/query positioning semantics. Use
only the prompt and working Cell caches in the router. Evaluate context-free and Oracle answer
lanes separately. Establish a development result before enabling independent holdout or a
product default change.
