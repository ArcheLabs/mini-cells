# MINICELLS-ASSOCIATIVE-RETRIEVAL-001

**PASS**

Completed the exact-key association development comparison.

Use a new independent holdout for confirmation.

## Development results

| Lane | First hop | Second hop (dual) | Exact set (single) | Exact set (dual) | Single over-expansion | Candidate Top-1 (single) | Candidate Top-1 (dual) |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 44/48 | 0/24 | 22/24 | 0/24 | 1/24 | 5/24 | 4/24 |
| proposed | 44/48 | 22/24 | 22/24 | 22/24 | 0/24 | 5/24 | 13/24 |
| oracle | 48/48 | 24/24 | 24/24 | 24/24 | 0/24 | 5/24 | 13/24 |

Exact association keys: 22/24 overall and 22/22 with the correct first hop.

## Mechanism checks

- first_hop_preserved PASS
- correct_entry_available PASS
- exact_key_given_correct_entry PASS
- second_hop_found_given_correct_entry PASS
- dual_exact_improved PASS
- single_exact_preserved PASS
- no_single_overexpansion PASS
