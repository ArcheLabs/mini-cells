# NAG003 FAST

**DIAGNOSTIC_COMPLETE**

Investigate the Backbone's answer generation with direct text evidence.

| Lane | Extraction at 96 | Extraction at 192 | EOS at 96 | EOS at 192 | New correct after 96 |
|---|---:|---:|---:|---:|---:|
| base | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| text_oracle | 50.0% | 50.0% | 0.0% | 0.0% | 0.0% |
| cell_oracle | 62.5% | 62.5% | 0.0% | 0.0% | 0.0% |

Cell Auto — NOT_EVALUABLE_SELECTOR_UNCALIBRATED.
Restart state matches — 8/8.

The 96-token metrics describe a prefix of the 192-token trace. Two independently executed 96-token checks per active lane are saved in the worker rows.
The archived NAG002 rows provide historical reference. See metrics.json for paired intervals.
