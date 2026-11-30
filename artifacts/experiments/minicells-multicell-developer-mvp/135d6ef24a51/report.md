# MiniCells Multi-Cell Developer MVP

**PASS**

Three native Cells were independently written, queried and restored in a fresh process.

Review the separate holdout retrieval, selection, composition and generation metrics.

## Holdout metrics

- retrieval — {'recall_at_1': 0.4444444444444444, 'recall_at_2': 0.75, 'full_coverage_at_2': 0.6666666666666666, 'n': 18}
- selection — {'exact': 0.25, 'no_answer_false_acceptance': 0, 'n': 24, 'positive_n': 18, 'no_answer_n': 6}
- composition — {'n': 6, 'automatic_em': 0, 'manual_em': 0}
- generation — {'single': {'n': 9, 'automatic_em': 0, 'manual_em': 0}, 'cross': {'n': 6, 'automatic_em': 0, 'manual_em': 0}, 'distractor': {'n': 3, 'automatic_em': 0, 'manual_em': 0}}
- performance — {'checkpoint_bytes': {'791c6bfd-220d-481a-ad91-369869bce0b2': 127795004, '8503bba7-46b8-4dfb-9f48-7c40b99d0c31': 122550783, 'add36d36-8407-46de-a3b7-8e905c3a6914': 120453153}, 'serialized_working_state_bytes': 370798940, 'mean_read_all_seconds': 2.916827913875011, 'mean_query_seconds': 8.276133672374987, 'two_cell_fusion_seconds': 6.584511379241944, 'peak_gpu_bytes': 3247932416, 'peak_query_working_gpu_bytes': 132559872, 'generation_tokens_per_second': 4.478972210669824, 'queries_per_second': 0.12082936786508329}
