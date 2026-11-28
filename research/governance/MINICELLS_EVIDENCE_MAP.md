# MiniCells Research History and Evidence Map

Updated 2026-10-30. This is a research history, not a count of successful directories. The inventory covers main snapshot `3a70e57e6fbf2c515fda239aae03641a66ff6d74`; historical synthesis below draws on the existing Research Ledger. Newer records still require source-level integration. **Full historical acceptance remains incomplete.** Original experiments and results are unchanged.

### Incremental evidence update — 2026-11-08, EPCLM-004

[M1 acceptance](../projects/cellular-language-models/experiments/epclm-004-unified-memory-10m/docs/M1-ACCEPTANCE.zh-CN.md) freezes the 10.13M E0 and records real T4 FP32 updates, checkpoint restoration, common assets and publication. MQAR remains 0/32; execution success is not memory efficacy. Kaggle saved version 366932788 was supplied by the user. [M2](../projects/cellular-language-models/experiments/epclm-004-unified-memory-10m/m2/README.md) adds parameter-matched E1 SWA, pinned official Mamba-1 PyTorch reference and Samba-lite with CPU engineering evidence; target T4 and native-kernel performance remain unverified. H1–H6 remain NOT_EVALUATED; no 20M/100M training or historical-result replacement. This addition does not extend the older inventory's completeness claim.

## 1. MiniCells Research Story

MiniCells began by asking whether computation could be organized as interacting, reusable Cells rather than a fixed monolithic model. Early foundations, self-organization, routing and growth experiments established implementable mechanisms and experimental vocabulary. They did not establish a natural Cell ontology, safe language learning, or hardware superiority.

The next question concerned function rather than parameter location: which existing behavior does a write affect? Core001/002 studied write effects and addressability; Core003 separated proposed updates from validated commits; Core004 investigated growth when safe writable freedom was exhausted. These are related research questions, not an assertion that experiment numbering proves chronology.

Core005 obtained a controlled positive result: bounded subspace certificates supported protected writes and growth without learner replay in a fixed-feature, linear-writable, explicitly routed synthetic setting. Core006 moved the question to real pretrained language-model representations. Protection and reuse had positive sub-results, but the system-level claim failed on all three formal seeds. The distinction between a useful protection mechanism and a working continual learner became central.

Constructive CLM pursued the complementary question of whether multiple Cells could actually compose computation. Its controlled linear-residual experiments supported composition and parts of a learned control plane. Supplied safety geometry and constrained operators remained essential conditions; these results did not automatically transfer to nonlinear language models.

Native M0/M1 demonstrated small-model next-token trainability. M2 then tested replay-free continual language learning: protection reduced forgetting, but approximately 43.9% A/TinyStories regression exceeded the registered 20% limit. R0/R0b showed why projecting gradients did not guarantee safe realized AdamW updates. Correcting the update transaction did not reverse M2's scientific outcome.

M3 added reusable capacity, but inserting children into global Top-K routing changed read ownership and retention still failed. M3R preserved root ownership and improved retention by about 2.5 percentage points relative to matched global growth, yet remained far from its absolute target. Address diagnostics and M3L narrowed the question further: can useful offline boundaries be decoded by the deployed router and a bounded historical summary?

**Current interpretation:** safe writes, added capacity, and safe read addressing are distinct requirements. Trainability is not continual learning; transaction correctness is not functional coverage; child reuse is not retention; offline geometry is not deployed addressability. Core009's carrier and sparse/local-effect work reinforces these distinctions. This interpretation is a synthesis of the cited studies, not a newly approved research direction.

The detailed historical summaries below retain both positive and negative evidence. They are adapted from the [Research Ledger](audits/RESEARCH_LEDGER.md), whose 2026-09-03 synthesis is not itself certification of every later experiment.

## 2. Master Research Timeline

Historical stages follow the [ownership migration map](historical-migration-map.md). Stage order is organizational, not a verified date or causal ordering. Experiment dates remain UNKNOWN where the source does not supply them. Original result labels are quoted rather than automatically converted into project-wide success.

### 01 Foundations / 02 Self-Organization / 03 Routing and Growth

#### Legacy experiments 001–026 — foundations, self-organization, routing and growth


**Claim / role**
Establish early feasibility of sparse Cell computation, self-organization pressure, routing, differentiation and growth before the formal continual-learning core.

**Evidence source**
`research/projects/cellular-computing/experiments/` through `research/projects/cellular-language-models/experiments/`, plus `research/governance/catalog.yaml`.

**Positive evidence**
- supplied the early architectural and experimental vocabulary used by later Core validations;
- demonstrated that sparse modular computation and growth mechanisms can be constructed;
- produced useful implementation components and negative controls for later work.

**Negative evidence / limitation**
- many experiments predate the later formal seed/protocol discipline;
- local or synthetic behavior from this period should not be promoted into current Native-CLM claims;
- the old catalog is incomplete relative to the modern validation tree.

**Formal status**
Historical evidence, heterogeneous strength.

**Known ceiling**
Architecture exploration and mechanism discovery.

**What it does NOT prove**
Natural Cell ontology, replay-free continual language learning, globally optimal local learning decisions, or bounded long-horizon growth.

**Engineering primitive obtained**
Sparse modular execution, explicit routing/growth scaffolds, early experiment harnesses.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

### 04 Continual Learning

#### Core 001 / 001B / 002 / 002B / 002C — knowledge subsumption and write-addressability foundations


**Claim / role**
Probe whether knowledge/write effects can be isolated, assembled, or recovered in controlled systems and whether superposition prevents useful write addressability.

**Evidence source**
`research/governance/validations/core-001-*`, `core-002-*`.

**Positive evidence**
Established controlled settings in which local write/effect structure is measurable and supplied the foundations for later transaction and certificate experiments.

**Negative evidence / limitation**
Controlled write-addressability does not establish that mature LLM checkpoints expose a stable deployable Cell boundary.

**Formal status**
Foundational controlled evidence; consult per-validation frozen result for exact claim.

**Known ceiling**
Mechanism-level write geometry.

**What it does NOT prove**
Task-free continual learning or natural modularity in pretrained Transformers.

**Engineering primitive obtained**
Local-effect measurement and transaction-oriented experimental framing.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

#### Core 003 — dependency-scoped transactional learning


**Claim / role**
Treat model changes as scoped transactions rather than unconstrained global mutation.

**Positive evidence**
Helped establish the useful distinction between a candidate local update and its accepted/committed effect.

**Known ceiling**
Scoped transaction mechanics do not decide whether the complete model is globally better.

**What it does NOT prove**
A local acceptance signal is a global model-quality oracle.

**Engineering primitive obtained**
Candidate/commit separation and dependency-scoped validation.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

#### Core 004 — growth-restored plasticity


**Claim / role**
Test whether adding capacity can restore learning when safe mutation of existing capacity is blocked.

**Positive evidence**
Growth restores plasticity in the registered controlled setting when the old-behavior evaluator rejects unsafe writes.

**Negative evidence / limitation**
Uses a controlled old-behavior oracle; later Native M3 shows that new capacity can still damage old behavior through read/routing ownership.

**Formal status**
**SUPPORTED — controlled**.

**Known ceiling**
Capacity rescue, not safe system-level growth.

**What it does NOT prove**
That growth is sufficient for continual learning or that the correct split/routing boundary is known.

**Engineering primitive obtained**
Append/expand as an escape from exhausted writable freedom.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

#### Core 005 — replay-free subspace-certified mitosis


**Claim**
Can bounded Cell-local subspace state replace raw historical replay for safe writes and saturation-triggered growth in a controlled continual-learning system?

**Evidence source**
[research/projects/continual-learning/experiments/core-005-subspace-certified-mitosis/validation/core-005-subspace-certified-mitosis/README.md](../../research/projects/continual-learning/experiments/core-005-subspace-certified-mitosis/validation/core-005-subspace-certified-mitosis/README.md) and frozen protocol/artifacts.

**Positive evidence**
- `SUBSPACE_CERTIFIED_MITOSIS_SUPPORTED` on formal seeds `80501/80502/80503`;
- certificate-growth produced 48/48 effective commits with zero cumulative positive historical regression in the registered history;
- no learner old-sample/old-label/replay access;
- growth rescued all registered forced collisions and children were reused;
- wrong-certificate causal control produced false-safe events and regression.

**Negative evidence / limitation**
- linear writable Cell;
- fixed feature coordinates;
- explicit routing;
- certificate is constructed from registered activations;
- synthetic conflict construction.

**Formal status**
**SUPPORTED — controlled**.

**Known ceiling**
Exact protection of the registered linear history plus controlled capacity rescue.

**What it does NOT prove**
A fixed sufficient certificate exists for arbitrary Transformer weights, language-scale activation spans stay low-rank, semantic routing is solved, or an opaque checkpoint contains reconstructable certificates.

**Engineering primitive obtained**
Explicit functional contracts, safe projected local writes, saturation detection, and growth as a transactional fallback.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

#### Core 006 — real-representation continual plasticity


**Claim**
Can the Core-005 style bounded state support replay-free continual learning on real pretrained language-model representations without rapid saturation or growth explosion?

**Evidence source**
[research/projects/continual-learning/experiments/core-006-real-representation-continual-plasticity/validation/core-006-real-representation-continual-plasticity/README.md](../../research/projects/continual-learning/experiments/core-006-real-representation-continual-plasticity/validation/core-006-real-representation-continual-plasticity/README.md).

**Positive evidence**
- real Pythia representations did not immediately fill the 64-D projected space;
- functional reuse increased;
- certificate writes reduced registered-history forgetting relative to unsafe writes;
- candidate retained substantial new-learning gain relative to replay;
- spawned children were reused.

**Negative evidence**
- `REAL_REPRESENTATION_CONTINUAL_PLASTICITY_NOT_SUPPORTED`, 0/3 formal seeds;
- spawned Cells covered ~65.6–68.8% of addresses, above the registered bound;
- address-based splits failed the registered conflict-relief requirement;
- detailed Kaggle artifacts were partly lost after session closure and were not reconstructed.

**Formal status**
**NOT SUPPORTED**, with positive sub-results.

**Known ceiling**
Real hidden-state low-dimensional/reusable geometry is useful, but routing address is not equivalent to a writable functional boundary.

**What it does NOT prove**
That semantic addresses are Cells, that growth remains bounded, or that the certificate mechanism alone solves continual learning.

**Engineering primitive obtained**
Real-model functional regression measurement and certificate-based damage reduction.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

#### Core 007 — functional-boundary discovery


**Claim**
Can write-demand/interference geometry provide a better split boundary than semantic address identity, and can that identity be recovered from inference-visible representations?

**Evidence source**
[research/projects/continual-learning/experiments/core-007-functional-boundary-discovery/validation/core-007-functional-boundary-discovery/README.md](../../research/projects/continual-learning/experiments/core-007-functional-boundary-discovery/validation/core-007-functional-boundary-discovery/README.md).

**Positive evidence**
- discovery selected `interference_cut` under the frozen mechanism-selection score;
- discovery showed high soft-Top2 oracle coverage and useful z/oracle agreement.

**Negative evidence / limitation**
- discovery is not confirmation;
- the first confirmation infrastructure lost a completed seed before durable checkpointing, forcing seed retirement;
- the main README still records later boundary work as an unresolved/negative integration area.

**Formal status**
The checked-in validation README is **confirmation incomplete / amended protocol**, not a supported scientific confirmation.

**Known ceiling**
Promising discovery geometry only.

**What it does NOT prove**
A stable deployable functional boundary, safe nonlinear updates, or autonomous CLM growth.

**Engineering primitive obtained**
Resumable per-seed checkpoint/publish discipline and explicit separation of discovery from confirmation.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

#### Core 008 family — certified functional atoms / equivalence / postmortem capacity


**Claim / role**
Interrogate whether increasingly local functional units can be certified and whether apparent Cell evidence survives causal/control analysis.

**Evidence source**
`research/governance/validations/core-008-*` and associated stage documents.

**Positive evidence**
Produced useful causal controls, functional-equivalence preflights and capacity diagnostics that narrowed which local effects deserve later testing.

**Negative evidence / limitation**
The family did not establish a universal natural Cell atom or a trained-language continual-learning solution. Some results are diagnostic/postmortem rather than formal model milestones.

**Formal status**
Mixed family; preserve per-validation statuses.

**Known ceiling**
Mechanism selection and causal diagnostics.

**What it does NOT prove**
That a local causal effect is a globally useful or stable Cell boundary.

**Engineering primitive obtained**
Stronger preflight/control methodology before expensive formal runs.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

#### Core 009 family — factorized/effect geometry and deployable addressability


**Claim / role**
Probe whether mature model write/effect geometry can supply sparse, persistent, compositional and deployable functional coordinates.

**Evidence source**
`research/governance/validations/core-009a-*`, `core-009b*`, `core-009c-*`, `core-009d-*`, plus branch-published artifacts where applicable.

**Positive evidence**
The family provides bridge evidence that pretrained-model representations/effects contain useful local and factorized signals worth decoding.

**Negative evidence / limitation**
The checked-in tree contains multiple sequential/revised 009 hypotheses, and not all branch-published outcomes are normalized into the main validation directories. The accumulated evidence has not established a stable, low-growth natural Cell boundary that transfers into Native continual-language success.

**Formal status**
**MIXED / family-level audit**; do not collapse the individual 009 decisions into one positive claim.

**Known ceiling**
Foundation-interface diagnostics.

**What it does NOT prove**
That sparse local effect geometry is the correct Cell ontology, or that effect addressability solves read/write ownership in a trained CLM.

**Engineering primitive obtained**
Functional-effect probes and a more disciplined interface between foundation-model diagnostics and CLM experiments.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

### 05 Language Validation: Constructive CLM

#### Constructive CLM-001 / 001B — coordinate formation and latent discovery


**Claim / role**
Can a persistent addressable coordinate system form from experience, including under the registered additive superposition scaffold?

**Positive evidence**
Both registered constructive claims are supported on their frozen formal seeds.

**Formal status**
**SUPPORTED — controlled**.

**Known ceiling**
Singleton-exposure and registered additive pair-superposition worlds.

**What it does NOT prove**
Arbitrary blind source separation or natural coordinates in pretrained LLMs.

**Engineering primitive obtained**
Learned coordinate/address formation in an engineered substrate.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

#### Constructive CLM-002 — long-horizon structure-tracking growth


**Claim / role**
Can growth track reusable latent structure rather than simply spawn one Cell per observation?

**Positive evidence**
Supported to the registered finite horizon: `N_final=4096`, 30 latent factors, 30 final Cells, finite-horizon fitted growth exponent ~0.663.

**Formal status**
**SUPPORTED — controlled finite horizon**.

**Known ceiling**
Finite-horizon evidence only.

**What it does NOT prove**
An asymptotic sublinear-growth theorem or language-scale bounded growth.

**Engineering primitive obtained**
Structure-tracking growth controller under known constructive assumptions.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

#### Constructive CLM-003 — protected learned/growing Cells


**Claim / role**
Integrate learned/growing Cells with replay-free protected writes.

**Positive evidence**
`PROTECTED_GROWING_CELL_INTEGRATION_SUPPORTED` on seeds `90511/90512/90513`.

**Formal status**
**SUPPORTED — controlled**.

**Known ceiling**
Learned root plus linear protected-write integration.

**What it does NOT prove**
Nonlinear Transformer Cell safety or Native continual-language success.

**Engineering primitive obtained**
Protected append/growth composition in an explicit modular substrate.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

#### Constructive CLM-004 — model-level multi-Cell computation


**Claim**
Can multiple learned Cells participate sparsely in nontrivial model-level simultaneous and order-sensitive sequential computation while preserving a protected mutation invariant?

**Evidence source**
[research/projects/cellular-language-models/experiments/constructive-clm-004-model-level-multicell-computation/validation/constructive-clm-004-model-level-multicell-computation/FORMAL_RESULT.md](../../research/projects/cellular-language-models/experiments/constructive-clm-004-model-level-multicell-computation/validation/constructive-clm-004-model-level-multicell-computation/FORMAL_RESULT.md).

**Positive evidence**
- `MODEL_LEVEL_MULTICELL_COMPUTATION_SUPPORTED`;
- seeds `90611/90612/90613`;
- all 17 registered gates pass;
- held-out simultaneous and sequential composition, sparse execution, route support/order recovery and protected mutation all pass.

**Formal status**
**SUPPORTED — controlled**.

**Known ceiling**
Controlled linear residual operators.

**What it does NOT prove**
Arbitrary nonlinear Transformer Cells, language generation, learned/endogenous routing/growth/write control, LLM-scale endogenous CLM or JAM execution.

**Engineering primitive obtained**
Sparse multi-module composition as a model-level structural primitive.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

#### Constructive CLM-005 — learned control-plane transition


**Claim**
Can routing/write/growth scaffolds transition to learned controllers while retaining earlier constructive invariants?

**Evidence source**
[research/projects/cellular-language-models/experiments/constructive-clm-005-scaffold-removal/validation/constructive-clm-005-scaffold-removal/FORMAL_RESULT.md](../../research/projects/cellular-language-models/experiments/constructive-clm-005-scaffold-removal/validation/constructive-clm-005-scaffold-removal/FORMAL_RESULT.md).

**Positive evidence**
- `LEARNED_CONTROL_PLANE_TRANSITION_SUPPORTED`;
- seeds `90811/90812/90813`;
- all 20 registered gates pass;
- learned router/growth/write heldout meta accuracy 1.0 in the registered world;
- bounded reusable children, sparse composition and replay-free protected behavior retained.

**Negative evidence / limitation**
Core-005 certificate basis and constrained update solver remain fixed safety primitives.

**Formal status**
**SUPPORTED — controlled**.

**Known ceiling**
Learned control plane over a supplied safety geometry in a controlled linear-residual world.

**What it does NOT prove**
Fully learned safety geometry, arbitrary nonlinear Cells, language-scale continual learning, asymptotic growth, or foundation-scale Native CLM.

**Engineering primitive obtained**
Learned candidate-control policies can coexist with deterministic safety/validation primitives.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

### 06 Native CLM

#### Native CLM v0 M0/M1 — architecture and next-token trainability


**Claim / role**
Can the Native CLM architecture execute and train end-to-end from next-token loss?

**Positive evidence**
- Stage-06 M0/M1 complete;
- canonical ~12.15M-parameter model trained successfully;
- validation loss `5.723429 -> 0.788535` and perplexity `305.9523 -> 2.2002` in the registered run;
- sparse active Cell fraction `2/8`.

**Formal status**
**SUPPORTED — trainability**.

**Known ceiling**
End-to-end trainability of a small token-predictive Native CLM.

**What it does NOT prove**
Continual learning, retention, autonomous growth or superiority to dense/MoE baselines.

**Engineering primitive obtained**
A real trainable Native-CLM test substrate for falsifying stronger mechanisms.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

#### Native CLM v0 M2 — fixed-topology replay-free continual language


**Claim**
Are fixed-topology protected Cells sufficient for replay-free continual language learning?

**Positive evidence**
- certificate projection reduced mean forgetting from ~0.2790 to ~0.2115;
- protected path preserved roughly 96% of unsafe plasticity in the registered run.

**Negative evidence**
- `NATIVE_CLM_V0_M2_REPLAY_FREE_CONTINUAL_LANGUAGE_NOT_SUPPORTED`;
- formal seeds `73211/73212/73213`;
- A/TinyStories regression ~43.9% against the registered <=20% target.

**Formal status**
**NOT SUPPORTED**, with partial causal value for protection.

**Known ceiling**
Protection helps, but fixed topology and current certificate semantics do not provide sufficient continual-language retention.

**What it does NOT prove**
Replay-free continual language learning or that better protection alone will solve the problem.

**Engineering primitive obtained**
Certificates as bounded regression guards, not as a complete learner.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

#### Native M2-R0 / M2-R0b — optimizer/update invariant audit


**Claim / role**
Determine whether the registered safe-gradient constraint survives the optimizer/parameter transaction.

**Evidence source**
- R0 published commit `c1f9e132b026efe24a0238e6ea333bdd2ae5fbdb`;
- R0b published commit `3addfea3e98c792bf487432f0ab22b787e2a4d49`.

**Positive evidence**
- R0 exposed that canonical AdamW grad projection does not imply safe realized update;
- R0b classifies the SGD reference issue as finite-precision parameter-transaction roundoff;
- R0b identifies `ADAMW_PRECONDITIONER_BREAKS_UPDATE_INVARIANT`;
- projecting the final realized AdamW update reduces committed p95 violation to ~`5.44e-6`, at the matched numerical floor.

**Important threshold discipline**
The SGD+weight-decay arm is not post-hoc promoted to a material structural violation: its excess factor (~3.95) remains below the preregistered material threshold 16.

**Formal status**
**SUPPORTED — mechanics/diagnostic**. R0b explicitly has `scientific_decision=false` and `native_clm_training_milestone=false`.

**Known ceiling**
Optimizer transaction correctness.

**What it does NOT prove**
Certificate semantic coverage, old-function sufficiency or continual-learning success; it does not change the historical M2 decision.

**Engineering primitive obtained**
`raw optimizer proposal -> realized-update projection/validation -> commit`.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

#### Native CLM v0 M3 — global-pool growth-restored continual language


**Claim**
Does adding fresh writable Cells restore continual-language retention after M2?

**Evidence source**
[research/projects/cellular-language-models/experiments/native-clm-v0-m3-growth-restored-continual-language/validation/native-clm-v0-m3-growth-restored-continual-language/FORMAL_RESULT.md](../../research/projects/cellular-language-models/experiments/native-clm-v0-m3-growth-restored-continual-language/validation/native-clm-v0-m3-growth-restored-continual-language/FORMAL_RESULT.md).

**Positive evidence**
- growth occurs and remains within its registered topology bound;
- children are reused 100% under the registered reuse metric;
- growth-phase plasticity and sparse compute survive;
- zero learner replay.

**Negative evidence**
- `NATIVE_CLM_V0_M3_GROWTH_RESTORED_CONTINUAL_LANGUAGE_NOT_SUPPORTED` on seeds `73411/73412/73413`;
- growth A regression ~0.484–0.494, worse than matched fixed protected topology ~0.429–0.442;
- global Top-K insertion changes read ownership even when a new child begins as an exact clone.

**Formal status**
**NOT SUPPORTED**.

**Known ceiling**
Fresh capacity is not enough; read ownership must also be preserved.

**What it does NOT prove**
That growth is generally useless. It falsifies the registered global-pool growth mechanism.

**Engineering primitive obtained**
A strong invariant for future expansion: **safe write growth requires safe read-address growth**.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

#### Native CLM v0 M3R — read-preserving / lineage-isolated growth


**Claim**
Does preserving top-level root read ownership make growth safe enough for continual retention?

**Positive evidence**
- root-route probe identities and birth root ownership are conserved;
- growth reaches 16 Cells with 100% registered child reuse;
- sparse compute, zero replay and plasticity remain;
- A retention improves by ~2.5 percentage points relative to matched global growth.

**Negative evidence**
- `NATIVE_CLM_V0_M3R_READ_PRESERVING_GROWTH_NOT_SUPPORTED`;
- A regression remains ~0.469–0.472, far above the <=20% absolute target;
- child execution remains broad across old and new domains.

**Formal status**
**NOT SUPPORTED**, with a positive causal sub-result for root read conservation.

**Known ceiling**
Top-level read ownership can be conserved; lineage-local parent/child functional addressing remains unresolved.

**What it does NOT prove**
That hierarchical routing is sufficient for continual learning.

**Engineering primitive obtained**
Lineage isolation as a safer expansion topology than unrestricted global insertion.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

#### M3R Address Diagnostic — local query geometry


**Claim**
Within a stable lineage, is the parent/child functional split present in current frozen query geometry or write/effect geometry?

**Positive evidence**
- 24/24 valid lineage edges in the canonical diagnostic;
- current cosine median AUC ~0.5315;
- free affine query probe median AUC ~0.9623;
- classification recorded in the research index as `QUERY_GEOMETRY_SEPARABLE`.

**Formal status**
**SUPPORTED — diagnostic only**, no new continual-learning seeds.

**Known ceiling**
The representation contains a recoverable offline local boundary; the deployed cosine rule does not decode it.

**What it does NOT prove**
That the boundary can be learned online without historical state, or that using it restores continual retention.

**Engineering primitive obtained**
Offline address diagnostics can distinguish representation failure from decoder/routing-rule failure.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

#### M3L Query-Sketch Gate


**Claim**
Can the useful lineage-local affine boundary be recovered without replaying old tokens/queries, using a compact rank-16 historical Gaussian query sketch plus the current conflict stream?

**Positive evidence**
- offline oracle median AUC remains high (~0.9281);
- rank-16 sketch is a near miss at median AUC ~0.8968;
- edge-floor, normalized-oracle-recovery, old-FPR and current-TPR gates pass.

**Negative evidence**
- frozen classification `QUERY_SKETCH_GATE_NOT_FEASIBLE` because registered median AUC >=0.9000 is missed.

**Formal status**
**NOT SUPPORTED — diagnostic**, no new continual-language seed claim.

**Known ceiling**
The registered compact sketch is insufficient under its frozen threshold; the remaining question is capacity/family, not whether query geometry contains signal.

**What it does NOT prove**
That all compact historical state is insufficient, or that raw replay is necessary.

**Engineering primitive obtained**
Historical address summaries can be audited explicitly for information capacity before another expensive training run.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

#### M3L-1 / later address-state diagnostics


**Claim / role**
Separate low-rank capacity limits from Gaussian-family/model-family limits using the exact frozen M3L samples and oracle.

**Formal status**
**ACTIVE / diagnostic in the checked-in research index**. Do not infer a new continual-learning milestone.

**Known ceiling**
Checkpoint-only mechanism diagnosis.

**What it does NOT prove**
Any improvement to M2/M3/M3R unless a later full registered model run transfers the mechanism.

**Engineering primitive obtained**
Escalate representation capacity only after a fixed-sample diagnostic identifies the actual bottleneck.

---


Synthesis source: [Research Ledger](audits/RESEARCH_LEDGER.md). Unstated chronology and successor relationships remain UNKNOWN.

### 07 Safe Model Evolution / 08 Hybrid CLM / Independent Native Sparse Paths

Experiment-level integration of these histories is still pending. Their project records exist, but neither project names nor README summaries substitute for verified results: [Safe Model Evolution](../projects/safe-model-evolution/README.md), [Cellular Language Models](../projects/cellular-language-models/README.md), [CLM Native](../projects/clm-native/README.md). No missing causal chain is invented here.

### Experiment evidence table — Qwen/Titans, addressing and native MoM

Reviewed 2026-11-29. This incremental review follows the related experiment families discussed in this research line. Rows refer to experiments or stages. Repeated runs and controls stay attached to their originating stage. Dates of experiments remain unstated unless the source records them. `PASS`, `SCORED`, `DIAGNOSTIC_ONLY`, `BLOCKED` and other outcome labels retain the meaning given by their own source. The engineering, functional and scientific fields are independent. These entries are retrospective evidence, with no new registrations or execution authorization.


#### Qwen + Titans and HAM

| Experiment / stage | Purpose | Recorded outcome | Scope and gate | Frozen source |
|---|---|---|---|---|
| Titans P1.1 | Test whether the memory branch helps and whether the benefit is content-specific. | Engineering PASS, scientific INCONCLUSIVE. Mean memory effect +0.08939. Correct-versus-donor specificity +0.000028 with a 95% CI spanning zero across 192 pairs. | Memory effect and content specificity are separate claims. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/titans-p1-1-13c8dbc1f67b/decision.json) |
| Titans P1.2 diagnostic | Replay P1.1 with checked corpus, donor, and checkpoint identity. | Replay, data integrity and read replay PASS. Diagnostic provenance incomplete. | P1.1 scientific status remains INCONCLUSIVE. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/titans-p1-2-e8d1ef9d29d9/decision.json) |
| Titans P1.2 training | Screen training configurations before confirmation. | SCREENING_COMPLETE. No confirmation candidates, Test sealed. The earlier smoke was SMOKE_ONLY. | Incomplete Kaggle version provenance. No confirmation result. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/titans-p1-2-training-screening-6dd0ee39a0ff/decision.json) |
| Titans P1.3 | Inspect memory content sensitivity and read behavior on frozen P1.1 checkpoints. | DIAGNOSTIC_ONLY on T4. Zero outer updates. Earlier executions included RUN_FAILED. | Checkpoint replay evidence only. No new scientific gate. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/titans-p1-3-diagnostic-ad7bb329998c/decision.json) |
| Titans P1.4 | Trace read-vector transfer after value-only intervention, holding keys fixed. | DIAGNOSTIC_ONLY. Six Step 0/200 checkpoints, 16 episodes each, on CPU. Includes equal-norm control. | An earlier run failed. Transfer measurements do not establish answer recall. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/titans-p1-4-6237e2b62b48/decision.json) |
| Titans P1.5 | Measure how fast-weight updates relate to retrieval response. | DIAGNOSTIC_ONLY. Six checkpoints, 16 episodes each, three conditions. P1.4 reproduction and instrumentation equivalence PASS. | Zero outer updates and incomplete provenance. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/titans-p1-5-b130bf0e5092/decision.json) |
| HAM-001 | Screen hybrid associative memory and establish H1 evidence. | SCREENING_COMPLETE. H1 PARTIAL, H2 NOT_STARTED. | Engineering screening is bounded to the recorded workload. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/ham-001-28598cf75641/decision.json) |
| HAM-001A | Test single-binding learnability and key/value dependence with C0–C4. | Three CPU seeds. Directional evidence in native geometry for both q=k and projected Q/K. | Controlled single-binding diagnostic. Multi-binding interference remains open. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/ham-001a-babd99c8a95e/decision.json) · [Control results](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/ham-001a-babd99c8a95e/formal/RESULTS.md) |
| HAM-002 | Screen DeltaNet and parallel hybrid alternatives. | PARALLEL_SCREENING. Validation-selected hybrid weight was zero. | Residual and model integration did not start. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/ham-002-1b0281ceecd3/decision.json) |
| HAM-003 | Screen DeltaNet and Titans standalone tasks before testing complementarity. | STANDALONE_SCREENING. Scientific decision PENDING and hybrid_started=false. | No hybrid complementarity outcome. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/ham-003-93ebbc9e3ce9/decision.json) |
| Titans Gate 0 / Gate 1 smoke | Validate the frozen Qwen/Titans engineering path and resume. | G1-A SMOKE_ONLY. Ten synthetic and ten FineWeb steps, resume equivalence PASS. | Earlier run failure and partial gate are preserved. Scientific status NOT_EVALUATED. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/titans-gate0-a08269652be2/decision.json) |
| QTR-1 | Assess the Qwen training-recipe rescue under matched starts. | ENGINEERING_ONLY. E0–E3 reported PASS on engineering checks. Holdout sealed. | No efficacy conclusion from engineering PASS. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/qtr-1-0e985012dcf2/decision.json) |
| Qwen3–Titans reproduction smoke | Exercise real-data forward/backward and checkpoint recovery. | ENGINEERING_SMOKE_PASS on the real-data smoke-and-restore stage. | Scientific status NOT_EVALUATED. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/qwen3-titans-smoke-f6b25c7aa631/decision.json) |

#### Memory addressing and MoM 340M

| Experiment / stage | Purpose | Recorded outcome | Scope and gate | Frozen source |
|---|---|---|---|---|
| MA-001.2 | Compare evidence judgments at event level on retrieved records. | SCORED, return code 0, DEVELOPMENT_ONLY. | SCORED records execution. The artifact supplies no top-level scientific pass. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/ma-001-2-semantic-8b6ed6e97cb1/decision.json) |
| MA-001.3 | Evaluate semantic event evidence and rejection on development data. | SCORED, return code 0, DEVELOPMENT_ONLY. | No independent confirmation outcome in the decision. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/ma-001-3-semantic-3feb1f2ea318/decision.json) |
| MA-001.4 | Exercise multi-Cell runtime, checkpoints, migration and address integration. | PASS on the reported runtime lane, DEVELOPMENT_ONLY. | Runtime feasibility and semantic routing quality require separate assessment. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/ma-001-4-runtime-5e905aff6b57/decision.json) |
| MA-001.5 | Measure follow-up semantic evidence routing. | SCORED, return code 0, DEVELOPMENT_ONLY. | Development evidence only. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/ma-001-5-semantic-cfee37229d2d/decision.json) |
| MOM-INT-001 preflight | Check native MoM cache and dependencies before integration. | BLOCKED_OR_ERROR. The strict cache/logit comparison failed. A separate attempt timed out installing FLA. | Integration efficacy was not evaluated by these runs. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/f655c9266bdcbb3b41867a21553c95fc88df58f4/artifacts/experiments/mom-int-001-preflight-ce94f6fb360b/decision.json) |
| MOM-ROUTE-001 | Compare Oracle, routed candidates and conflicting knowledge in frozen MoM 340M. | PARTIAL_PASS. Oracle 12/12, global Top-16 records 10/12, five flips after incorrect conflicting writes. | Top-16 fed 16 of 18 records. The selected Cell set did not control that input path. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/7751026b94af16bc8b031e6d689e6c9a8c51aede/artifacts/experiments/mom-route-001-ec458cbf2f45/decision.json) |
| MOM-ROUTE-002 | Make selected Cells determine MoM inputs and test conflict order. | PARTIAL_PASS. Oracle 12/12, Routed 8/12, multi-Cell coverage 3/3, no unselected-Cell leakage. | Routed missed its 9/12 gate. Wrong-later order flipped 5/5, reverse order 2/5. Rejection remains weak. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/b85f0cbdaec65c044d97028648cd788b9b6c2ead/artifacts/experiments/mom-route-002-ea0f1c449700/decision.json) |
| MOM-STATE-001 | Test sequential writes, read-only query, fresh-process restoration and continuation. | BASELINE_MISMATCH. Restored starting tensors matched, 211 state fields differed after continuation, all 25 margin directions matched. | Persistence and continuation reproducibility are separate. Full state protocol remained incomplete. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/6cc45cdc2b81b66d34a5ba0cdb6eef3b88957f70/artifacts/experiments/mom-state-001-9272ec8bdab2/decision.json) |
| MOM-STATE-DIAG-001 | Separate serialization, fresh-process restore and fresh recomputation. | DIAGNOSTIC_MISMATCH. Same-process restore matched. Independent rebuilds diverged without importing a checkpoint. | Supports runtime reproducibility as an open problem. No specific operator isolated. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/7933e9eed9597e525df31c896817c3ac1b5195ef/artifacts/experiments/mom-state-diag-001-146a89335d59/decision.json) |
| MOM-STATE-DIAG-002 | Localize discrepancies with operator and sequence-path controls. | DIAGNOSTIC_MISMATCH under the zero-tolerance gate. | Retain the original mismatch without attributing all drift to one operator. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/5f946b3d2f1fa6484bde63cbff0ca687f3ebd6a6/artifacts/experiments/mom-state-diag-002-945e1b047206/decision.json) |
| MoM-Native Cells engineering | Exercise native Cell lifecycle and recall after restoring state. | ENGINEERING_CHECKS_COMPLETE. A prior run was BLOCKED by the BF16/FP16 hardware check. | Engineering checks remain distinct from functional recall in random facts. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/139816e0212cbff022d26dbcce1e3b6d35639999/artifacts/experiments/mom-native-cells-fd68aeab620d/decision.json) |
| MoM Compositional Recall v2 | Use disjoint two-hop facts and cross both Cell value assignments. | DIAGNOSTIC_COMPLETE. 0/32 queries followed all four mappings locally and after restore. | The tested composition path did not pass the four-mapping test. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/e77a98d2a0be601467d44b9f008e2dfbc94786cd/artifacts/experiments/mom-compositional-recall-v2-8a698fb44b8f/decision.json) |
| MOM-MULTICELL-FUSION-001 | Compare native per-layer fusion modes and routing controls. | Engineering checks complete. Eight modes yielded 63–65/128 Top-1 and all reached 0/32 four-mapping successes. | No composition win. Earlier preflight/runner blocks are retained. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/94c85860f43d7e19cac38c34935fc5eb719885d1/artifacts/experiments/mom-multicell-fusion-001-5d1ecb346c63/decision.json) |
| MOM-MULTICELL-RESIDUAL-001 | Screen Gated Delta Rule residual and shared-read signals for Cell relevance. | DEVELOPMENT_ONLY. Routed relative residual AUROC 0.7696. Shared read norm AUROC 0.8233 on the 384-query expansion. QA Exact Match remained zero. | Retrieval signal with forced selection in the screening. Rejection and end-to-end QA remain unproven. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/2a5ffb6821060cb5894287dedb9be45e77c3f0eb/artifacts/experiments/mom-multicell-residual-001-9faa43648f9a/decision.json) |

#### MoM 1.3B, continuation and MVP

| Experiment / stage | Purpose | Recorded outcome | Scope and gate | Frozen source |
|---|---|---|---|---|
| T4 1B capacity engineering | Qualify the designated native MoM 1.3B checkpoint and T4 capacity suite. | FULL PASS for the engineering run. A separate single-GPU preflight passed. The initial run was BLOCKED on checkpoint identification. | Resource and runtime checks have their own workload. This result does not transfer to knowledge recall. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/d480bf23926cc72adc2b9c2ff3919406375d0438/artifacts/experiments/minicells-t4-1b-capacity-001/33c9856baf45/decision.json) |
| MVP Quality 001 | Compare Base, Oracle, Irrelevant and Auto Cell QA. | Engineering PASS, quality FAIL. Teacher-forced NLL 5.763, 6.675, 6.337 and 6.430 respectively. | Oracle degradation motivated base and Cell-path investigation, separate from routing. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/8a078286380a0f95a55bacfdf80193274f943d9e/artifacts/experiments/minicells-mvp-quality-001/2a749bd93a77/decision.json) |
| Root Cause 001 Phase A | Audit reference parity and generation in the base native runtime. | Engineering PASS, Phase A gate FAIL. Phase B remained separate. | Later corrections require their own receipts and gates. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/965eb81959a7f840940b76613a62976c72c6ff95/artifacts/experiments/minicells-root-cause-001/1988d78d3166/decision.json) |
| MoM Memory Bridge 001 | Compare empty, Live, recurrent-only and Full-State single-Cell reads on the matched historical fixture. | Engineering PASS, DEVELOPMENT_ONLY. Positive margins 2 with empty state and 9 on each of the exact Live, recurrent-only and Full-State lanes. | Small historical development fixture. No product QA or capacity implication. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/6f3f5dd8072685c657cafe4753c3f0a92bdd5faf/artifacts/experiments/mom-memory-bridge-001/0b117b5493e8/decision.json) |
| M0 Developer Preview | Validate SDK writer, reader and release checks independently of M1. | Writer and reader PASS, release_tests FAIL, overall FAIL. | Do not promote this record to release acceptance. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/3e3495746995cfd3a9aaf2eedf45c7aba1a5df85/artifacts/experiments/minicells-m0-developer-preview/1e68ea0ec84c/decision.json) |
| M1-001 Value Swap | Test causal tracking of a written value under a frozen single-fact protocol. | Full-context 30/30 and recurrent-only 30/30. Mean paired margin gain 48.668, bootstrap 95% CI [47.498, 49.815]. | Two-candidate controlled reference task. A separate attempt was INVALID. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/7744e8c63dcb2b7085ec58b9a9a948bb694eec14/artifacts/experiments/minicells-m1-001-value-swap/1e68ea0ec84c/decision.json) |
| M1-002 capacity pilot | Probe multi-fact capacity with the broadened task protocol. | INVALID. Full-context and single-fact controls failed despite engineering PASS. | Zero recalls in this invalid run do not estimate capacity. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/e421c530e39eed2ab00314bd3de72c0a790395cb/artifacts/experiments/minicells-m1-002-capacity/1eab5f00686a/decision.json) |
| M1-002A Bridge | Isolate changes in project, encoding, candidate count and wording. | BRIDGE_GATE_FAILED. Full-context vs legacy Cell: Reference 12 vs 12, Anchor 12 vs 12, Encoding 11 vs 7, Candidates 8 vs 0, Wording 12 vs 0, Combined 6 vs 0. Each arm has 12 episodes. | Legacy Cell results are distinct from later Full-State results. Capacity extension on this lane did not start. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/d9fca132573de69da91b164dcdc44f66e7b41ca3/artifacts/experiments/minicells-m1-002a-bridge/115bf4b2219e/decision.json) |
| M1-002B reference capacity | Measure each independent swapped fact under the validated original reference protocol. | PASS at 1, 3, 8 and 16 facts, 12/12 each. At 16 facts, 192/192 individual swaps. Earlier run failed Stage 0. | Two-candidate reference capacity only. No multi-candidate or general-language capacity claim. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/6ceab994ab4201da26eaac5086c90b30341c19b0/artifacts/experiments/minicells-m1-002b-reference-capacity/7f4181ce38e1/decision.json) · [Level results](https://github.com/ArcheLabs/mini-cells/blob/6ceab994ab4201da26eaac5086c90b30341c19b0/artifacts/experiments/minicells-m1-002b-reference-capacity/7f4181ce38e1/report.md) |
| M1-002A-R1-A | Test Full-State serialization and numerical equivalence for continuation. | Engineering PASS, equivalence FAIL. 24 layers, 263 tensors. Same-process passed and fresh-process continuation exceeded historical bounds. | R1-B held. Initial cache coverage failure is a separate prior run. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/4e65d9b5ca3012151baf6c4e241337703d3e228d/artifacts/experiments/minicells-m1-002a-r1-full-state-bridge/e86a3c239473/decision.json) |
| R1-A2 | Continue the same Bundle in the live process and two independent restore processes. | FAIL, RESTORED_WORKERS_DIVERGED. Identical starting state and unchanged Bundle under the integrity check. | Execution drift remains after exact starting-state verification. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/81c89c6834f4cd6fbb24954d52b3190246be5807/artifacts/experiments/minicells-m1-002a-r1-a2-continuation/310336a081b9/decision.json) |
| R1-A3 | Repeat exact-start trials and replay the first observed operator boundary. | FAIL_ROOT_CAUSE_UNRESOLVED. P3 differed from the other workers. Replay did not isolate the causal operator. | A first nonzero boundary is an observation. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/818c9625f46f9450c49500cfab54a4c9dbc71101/artifacts/experiments/minicells-m1-002a-r1-a3-live-vs-restored/1349bcc11ee1/decision.json) |
| R1-A3.1 | Check whether per-process L2 Norm autotune choices explain the A3 divergence. | INCONCLUSIVE. Different selected configurations yielded identical observed boundary tensors for this replay. | Two prior runs were BLOCKED on A3 Bundle recovery. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/3647b6894ce70f94abd3fcf53329c9eb3c75f741/artifacts/experiments/minicells-m1-002a-r1-a3-1-l2norm-autotune/5f1c177d2c0c/decision.json) |
| R1-A3.1 config grid | Replay all 25 native launches on the exact archived FP16 inputs. | CONFIG_DEPENDENT_OUTPUT. Only BT=8, warps=16 diverged, about 3.81e-6. | Shows a possible mechanism. Historical execution did not log that configuration. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/df39c7d6394b1b5175597abb5a36ae550272db11/artifacts/experiments/minicells-m1-002a-r1-a3-1-l2norm-config-grid/85dfc5f32b13/decision.json) |
| R1-A3.2 | Fix one verified L2 Norm configuration end-to-end. | Engineering PASS, equivalence FAIL. 12/27 comparisons exceeded frozen bounds. | One fixed configuration did not eliminate runtime drift. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/45f95af8a66cf4a5ee9d9b88ebd4a3e754e52a9b/artifacts/experiments/minicells-m1-002a-r1-a3-2-l2norm-fixed-e2e/76daa0c1712f/decision.json) |
| R1-A3.3 | Isolate extra SDK Write history before the same restored query. | Engineering PASS, equivalence FAIL. 2/10 comparisons passed. Both arms showed internal variation. | Extra Write history alone did not explain the earlier grouping. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/91e8c1af3ff580f1e90e9ddb493c3d70fd8a7de2/artifacts/experiments/minicells-m1-002a-r1-a3-3-process-history/20eed975ba41/decision.json) |
| R1-A3.4 | Check whether observed runtime drift changes the original M1-002A Bridge judgments. | Engineering PASS, NO_FUNCTIONAL_EFFECT_OBSERVED. Eight of ten numeric probe comparisons exceeded bounds, but zero strict correctness flips across 1,728 scoring records. Combined 6/12 on all six lanes. | DEVELOPMENT_ONLY. R1-A unpassed, R1-B not authorized. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/16104cb09716320c76c0af4618395bb4f2d7c7d0/artifacts/experiments/minicells-m1-002a-r1-a3-4-functional-impact/2fbb4dad15ef/decision.json) · [Functional report](https://github.com/ArcheLabs/mini-cells/blob/16104cb09716320c76c0af4618395bb4f2d7c7d0/artifacts/experiments/minicells-m1-002a-r1-a3-4-functional-impact/2fbb4dad15ef/functional_impact_report.md) |
| Multi-Cell Developer MVP | Validate three independent Full-State Cells on T4 and assess calibrated Read All and generation on a separate holdout. | Engineering PASS, LIMITATIONS_OBSERVED. Fresh-process states matched. Recall@1 44.4%, Recall@2 75.0%, full coverage@2 66.7%. Auto set match 6/24, false accept 0/6, answerable queries rejected 16/18. Auto/manual EM 0/18, cross-Cell EM 0/6. | DEVELOPMENT_ONLY. Keep manual selection available. Persistence and fusion execution pass on the tested paths. Automatic routing and final QA remain experimental. | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/030799752f6083d5452d6422a1a3a029fba9bd53/artifacts/experiments/minicells-multicell-developer-mvp/135d6ef24a51/decision.json) · [Holdout metrics](https://github.com/ArcheLabs/mini-cells/blob/030799752f6083d5452d6422a1a3a029fba9bd53/artifacts/experiments/minicells-multicell-developer-mvp/135d6ef24a51/metrics.json) |

#### Held gates and rerun history

- **Availability and provenance.** Many Kaggle outputs do not carry a numeric Saved Version ID. Immutable Git commit and artifact paths identify the receipts. Where a source reports `INCOMPLETE_PROVENANCE`, that label still applies. The original individual `decision.json` and protocol remain authoritative.
- **Partial and unsuccessful attempts.** Material attempts include [P1.3 execution failure](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/titans-p1-3-diagnostic-cfca1660a616/decision.json), [P1.4 execution failure](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/titans-p1-4-28fa8829b891/decision.json), [Titans Gate 0 partial](https://github.com/ArcheLabs/mini-cells/blob/32048a03fa297cd8ab481d34ed86f115de534169/artifacts/experiments/titans-gate0-10f43fa7c3bb/decision.json), [MoM installation timeout](https://github.com/ArcheLabs/mini-cells/blob/d0c80e3bafcefe8646feba69e3168e0284e1f451/artifacts/experiments/mom-int-001-preflight-42f088718dec/decision.json), [MoM Native dtype block](https://github.com/ArcheLabs/mini-cells/blob/f605245235e99aa007362ea9ab2e1914fd7863b0/artifacts/experiments/mom-native-cells-780ea42a1695/decision.json), [fusion factorization preflight block](https://github.com/ArcheLabs/mini-cells/blob/627d7eaf57c20b22b9fa780a68a5afce0ca7fbd4/artifacts/experiments/mom-multicell-fusion-001-c3ce8d319813/decision.json), [initial T4 checkpoint block](https://github.com/ArcheLabs/mini-cells/blob/3967b6b49fd536e5e4cb36abd721c6235a36e737/artifacts/experiments/minicells-t4-1b-capacity-001/60fac75306ea/decision.json), [T4 single-GPU preflight PASS](https://github.com/ArcheLabs/mini-cells/blob/3d068d1f80e99756c4cd7e50ba3f0ab868079195/artifacts/experiments/minicells-t4-1b-capacity-001/4230429be5ba/decision.json), [M1-001 invalid attempt](https://github.com/ArcheLabs/mini-cells/blob/c2c806beac422a2bef7631d73fbc421ae5b4bf3f/artifacts/experiments/minicells-m1-001-value-swap/2cf775eb5373/decision.json), [M1-002B Stage 0 failure](https://github.com/ArcheLabs/mini-cells/blob/7ead579874d79fad452654bb197b0227295b337e/artifacts/experiments/minicells-m1-002b-reference-capacity/ee005be086f6/decision.json), [R1-A coverage failure](https://github.com/ArcheLabs/mini-cells/blob/7a6b20c832b6b742e3ad574c7891dd8bf47dd4dd/artifacts/experiments/minicells-m1-002a-r1-full-state-bridge/aa848c852027/decision.json), [A3.1 input-blocked run](https://github.com/ArcheLabs/mini-cells/blob/2678ab748ed61aecfe1c7cb16bcc809daabfbbcf/artifacts/experiments/minicells-m1-002a-r1-a3-1-l2norm-autotune/1b56554fb5ae/decision.json). Later measurements coexist with these records.
- **Unresolved or unreviewed.** MA-001 baseline and MA-001.1, plus Root Cause 001 A.1–A.4 substage-level decisions, still require reconciliation with their original artifacts in this review. This is a review gap and carries no outcome. The MA-002 independent holdout and MA-003 Titans integration are outside this reconciliation. The recorded R1-A numerical gate remains unpassed, R1-B remains unauthorized, and Developer MVP did not start Capacity. The historical M1-002B capacity run belongs to its separately scoped reference protocol.
- **Post-result interpretation.** The Developer MVP can preserve and combine the tested Cell states at runtime. The measured Read All selector over-rejected valid queries, while manual selection still did not yield strict answer-level success in the three-seed holdout. A3.4 weakens the numerical-drift explanation for its particular generalization failures. It leaves the broader reproducibility and generative-quality questions open.

## 3. Research Line Evolution

Continual-learning research progressed from scoped writes to protection under constrained writable capacity, then to growth and functional addressing. Core006 explicitly identifies Core005 as its parent. The Native M2/M3/M3R sequence, as described in the Ledger, separates optimizer correctness, capacity rescue, root read ownership and lineage-local addressing. Constructive CLM provides controlled positive evidence for composition; it does not invalidate the failures observed in different, less scaffolded settings.

## 4. Cross-Experiment Evidence and Stable Claims

| Claim ID | Bounded claim | Status | Evidence and limitation |
|---|---|---|---|
| EM-C001 | Core005 supports certificate-protected writes and growth in its registered linear setting | SUPPORTED | [Core005 results](../projects/continual-learning/experiments/core-005-subspace-certified-mitosis/artifacts/RESULTS.md); not arbitrary nonlinear Cells |
| EM-C002 | Core009B-1 supports carrier causal sufficiency in its confirmation setting | SUPPORTED | [Confirmation results](../projects/continual-learning/experiments/core-009b1-carrier-causal-sufficiency/artifacts/confirmation/RESULTS.md); not reuse/addressability/growth |
| EM-C003 | The tested Core009C candidate family met all discovery gates | CONTRADICTED | [Discovery results](../projects/continual-learning/experiments/core-009c-sparse-local-effect-geometry/artifacts/discovery/RESULTS.md); restricted search, not impossibility |
| EM-C004 | M3W-0 establishes successful new Native CLM training | NOT_ESTABLISHED | [M3W-0 results](../projects/cellular-language-models/experiments/native-clm-v0-m3w0-write-drift-restoration/artifacts/RESULTS.md); checkpoint-only diagnosis |
| EM-C005 | General continual language learning or order-of-magnitude LLM speedup is established | NOT_ESTABLISHED | [Ledger](audits/RESEARCH_LEDGER.md), [native project scope](../projects/clm-native/README.md); controlled mechanisms do not establish this |
| EM-C006 | Core006 establishes system-level real-representation continual plasticity | NOT_ESTABLISHED | [Formal decision](../projects/continual-learning/experiments/core-006-real-representation-continual-plasticity/artifacts/decision.json); 0/3 passes, positive sub-hypotheses retained |
| EM-C007 | Frozen single-Cell MoM tracks the written value under the reference protocol | SUPPORTED | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/7744e8c63dcb2b7085ec58b9a9a948bb694eec14/artifacts/experiments/minicells-m1-001-value-swap/1e68ea0ec84c/decision.json) and [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/6ceab994ab4201da26eaac5086c90b30341c19b0/artifacts/experiments/minicells-m1-002b-reference-capacity/7f4181ce38e1/decision.json). Two candidate answers and frozen prompts bound the claim. |
| EM-C008 | A3.4's observed drift changed strict correctness on the frozen M1-002A Bridge | CONTRADICTED | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/16104cb09716320c76c0af4618395bb4f2d7c7d0/artifacts/experiments/minicells-m1-002a-r1-a3-4-functional-impact/2fbb4dad15ef/decision.json). Zero flips across six lanes. Eight of ten numeric probes still exceeded their historical bounds. |
| EM-C009 | The tested Multi-Cell MVP preserves three independent native states through fresh-process restore and executes selective fusion on T4 | SUPPORTED | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/030799752f6083d5452d6422a1a3a029fba9bd53/artifacts/experiments/minicells-multicell-developer-mvp/135d6ef24a51/decision.json). Engineering scope only. Automatic retrieval and generated answer quality remain open. |
| EM-C010 | The tested Developer MVP demonstrates reliable automatic routing and cross-Cell answer generation | NOT_ESTABLISHED | [Decision / run](https://github.com/ArcheLabs/mini-cells/blob/030799752f6083d5452d6422a1a3a029fba9bd53/artifacts/experiments/minicells-multicell-developer-mvp/135d6ef24a51/decision.json). Six of 24 exact selections, all on no-answer cases. Strict cross-Cell EM 0/6 even under manual selection. |

Protection has positive evidence in Core005/Core006/M2, while Core006 and M2 fail their system-level goals. Capacity rescue in Core004 does not make Native M3/M3R successful. Constructive004/005 support controlled composition, not arbitrary nonlinear language computation. These are cross-study interpretations, not extra experimental observations.

### Status mapping and revision history

Experiment Outcome, Claim Status and review state are separate. A recorded formal failure maps to Outcome FAIL; the broader positive research hypothesis may remain NOT_ESTABLISHED rather than impossible. Original labels such as SUPPORTED—controlled remain quoted in the history.

This revision corrects EM-C001 from ESTABLISHED to SUPPORTED to match the controlled evidential scope. EM-C006 previously used CONTRADICTED for the narrower proposition that all seeds passed; the current formulation records the unresolved system-level positive hypothesis while preserving its 0/3 failure fact. Earlier wording remains in Git history; these are interpretation corrections, not changes to experimental results.

## 5. Complete Experiment History: Migration Status

The detailed families above are integrated narrative, not a certification of complete coverage. The [discovery inventory](audits/EVIDENCE_MAP_INVENTORY.md) remains an audit appendix. Its 141 directories are work units, not 141 independent experiments. Families, runs, seeds, diagnostics, engineering validations, proposals and governance records must be distinguished before experiment totals can be certified. IDs require namespaces; an unqualified `001` is not globally unique.

Review states are NOT_YET_REVIEWED, RESULT_NOT_FOUND_AFTER_REVIEW, INSUFFICIENT_EVIDENCE, CONFLICT_REVIEW_REQUIRED and NOT_AN_INDEPENDENT_EXPERIMENT. The 137 unclassified work units are NOT_YET_REVIEWED, not evidence that their results are absent. The 39 unowned identity declarations and two potential same-run status differences remain explicit audit tasks.

## 6. Current Research Assessment

The supported foundation consists of controlled mechanisms, bounded diagnostics and trainability in identified settings. Functional protection, plasticity, addressing and actual cost have not yet been established together as a general language-learning system. Parameter count and sparse execution are not measured latency gains. Long-term research value does not establish short-term product value, and a current product limitation does not disprove basic research potential.

### Open research questions

| ID | Question | Evidence gap |
|---|---|---|
| EM-Q001 | Do linear certificates transfer to nonlinear language models? | Cross-setting confirmation |
| EM-Q002 | Can causal carriers be deployed, addressed and reused? | Sufficiency versus addressability |
| EM-Q003 | Do local paths improve quality and actual cost? | Matched controls and hardware measurement |
| EM-Q004 | Can restoration diagnostics enable safe new learning? | Diagnosis versus a trained learner |
| EM-Q005 | Which historical revisions have documented causal dependencies? | Source-level chronology and identity resolution |

Questions are not approved experiments. No resource or training authorization is created by this Map.

### Decision history

- EM-D001, date UNKNOWN: preserve controlled versus system-level evidence boundaries, as recorded in the Ledger.
- EM-D002, date UNKNOWN: the native-sparse-path project describes itself as independent of paused expensive CLM-Bridge follow-up; see its project README. This is an existing statement, not a new decision.
- EM-D003, 2026-10-30: establish a unified evidence view without rewriting experiment records.

### Update history

2026-10-30: initial main discovery index; subsequent research-history restructuring; this audit removes duplicated old template sections, switches the primary narrative to English, reconciles claim labels and refreshes structural/link checks. Full historical acceptance remains pending, especially stages 07/08 and unreviewed work units.

2026-11-29: reconciled the Qwen/Titans, HAM, MA, MoM and Developer MVP experiment series against pinned run receipts. Added bounded claims EM-C007–EM-C010. The prior inventory coverage statement and original decisions are unchanged.
