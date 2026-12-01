# Cell addressing

Automatic mode scores written Cells in a joint read using Shared Read Output
Norm and defaults to the first two Cells. Ranking and fallback details appear
in QueryResult. An empty registry, empty Cells or rejection can yield a
backbone-only reply. A storage with no written Cells returns no_written_cells.

The selector status defaults to uncalibrated. To install development-fit
calibration pass a mapping or JSON path to configure_selector with
selector_version (shared-read-output-norm-joint-v1), model_fingerprint,
top_k, abstain_threshold and development_id. An identity mismatch discards the
artifact threshold and reports calibration_mismatch. The constructor option
selection_threshold is a manual threshold and does not confer calibrated status.
Use a strict identity match for learned thresholds.

Specify a list of UUIDs to bypass scoring. An empty list selects the backbone.
Shared norms are specific to a model, token stream and selector implementation.
See [limitations](limitations.md) for historical routing evidence.


## 1.3B T4 recovery candidate

On the pinned 1.3B T4 profile the SDK ranks written Cells with Routed Relative
Residual and the original internal question prefix. Top-K and the public
natural-language interface are unchanged. Shared Norm thresholds configured
through the existing API apply as eligibility checks under their original
public encoding. The reported ranking scores on this profile are residual
scores. The final Multi-Cell T4 regression gate is pending.
