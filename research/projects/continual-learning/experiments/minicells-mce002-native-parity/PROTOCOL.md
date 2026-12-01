# MCE-002A Native Baseline Parity

Development diagnostic on the 16 previously observed MCE-002 FAST questions.
Run 48 free generations, with 16 matched triples.

| Lane | Execution |
| --- | --- |
| Native Base | Empty native working cache, then query |
| Native Full Context | Feed the exact original Single Cell write document in 32-token chunks into a fresh native cache. Continue on that same in-memory cache for query and decode. |
| Single Cell | Write the same document via the public SDK into an isolated Full-State Cell, then issue a read-only public query. The query loads its persisted state. |

Use MoM 1.3B and the frozen model, tokenizer, dependencies and FP16 T4
profile from MCE-002 FAST. Native refers to the no-Cell forward path of this
same pinned runtime, including its T4 compatibility profile. The native lanes
use the same greedy generation function, 96-token budget, EOS policy, query
prefill batching and answer cue as the public Cell lane. Verify matched query
IDs and actual write chunks. Freeze the entire original Single Cell document
with all 16 facts and its existing ordering. Build a fresh native working
cache for every question. Keep Cell queries read-only.

The public query path restores recurrent state with `conv=False, cursor=False`.
Native Full Context keeps both. The native and Cell writes also use their
respective forward entry points. Log the boundary cursor and populations of
recurrent and convolution layers. This comparison can localize a quality gap to
the Cell path overall. It cannot attribute it to Conv State, Cursor, writing or
reading individually.

## Review

Blind-review the full 48 texts with the MCE-002A rubric. Report correct, complete,
relevant, serious repetition and contradiction per lane. Report paired wins,
losses and ties and retain all discordant examples for Full Context versus
Single Cell. Report EOS count, budget exhaustion and generated lengths by lane.
The previous absolute MCE-002A answer quality thresholds can be reported
separately. Native Full Context must demonstrate usable answers before drawing
conclusions about substitution. A small paired diagnostic provides evidence on
this fixture. Any formal noninferiority claim requires a separate approved
margin and sample-size plan. Free generation and candidate scoring answer
different questions.

If Native Full Context also struggles, the experiment does not isolate a
Cell-specific cause. If native context works reliably and Cell results degrade,
investigate Cell-boundary behavior in a separate controlled experiment. Failure
to emit EOS does not establish a stopping bug. The signed MCE-002A release
decision remains the historical record.

Run the standalone Python script on the original Kaggle notebook with **GPU T4
x2**, internet, and the existing `GITHUB_TOKEN`. The script publishes the raw
records, runtime receipts, and review queue. When publication fails, set
`MCE002_PARITY_RECOVERY` to the original completed Kaggle Output directory to
publish those records without running inference.
