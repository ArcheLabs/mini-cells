# Portable Cells

A Full-State v2 Cell is a ZIP archive containing manifest.json,
cache_structure.json and cache_state.safetensors. It carries model and tokenizer
identity, revision and lineage, cache cursor, recurrent and convolution state,
and hashes. Validation checks schema, IDs, identity, structure, tensor names,
shapes, dtypes and finite values.

A new document or query starts a fresh interaction stream using the stored
recurrent memory. A resumed write restores the exact in-progress cache after
matching text hash, revision, model identity and chunk size. A query commits the
input snapshot only. Revision history lists metadata for prior commits. Keep
separately exported bundles if you need older state contents.

Compatible v1 artifacts support read-only query and export. Updating a v1
artifact raises CellStateIncompleteError. Imports with an existing UUID raise
an error. Use fork to create a new ID with independent state and a parent link.

Close the first runtime before opening the same registry in a new process.
File-based transactions roll back interrupted commits when storage reopens.
