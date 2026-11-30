# MiniCells Multi-Cell Developer MVP

**PASS**

Three native Cells were independently written, queried and restored in a fresh process.

Review ranking, rejection, cardinality, candidate probability and free generation separately.

## Historical development replay metrics

- candidate_probability — {'single': {'n': 9, 'base_correct': 1, 'oracle_correct': 8, 'mean_margin_delta': 5.178732356929686}, 'cross': {'n': 6, 'base_correct': 0, 'oracle_correct': 1, 'mean_margin_delta': 8.670855245839144}, 'distractor': {'n': 3, 'base_correct': 0, 'oracle_correct': 3, 'mean_margin_delta': 8.05264995402346}}
- retrieval — {'recall_at_1': 0.7222222222222222, 'recall_at_2': 0.8611111111111112, 'full_coverage_at_2': 0.8333333333333334, 'n': 18}
- selection — {'exact': 0.3333333333333333, 'no_answer_false_acceptance': 0.8333333333333334, 'n': 24, 'positive_n': 18, 'no_answer_n': 6, 'answerable_acceptance': 0.6666666666666666, 'cardinality_exact_when_accepted': 0.6666666666666666}
- composition — {'n': 6, 'automatic_em': 0, 'manual_em': 0}
- generation — {'single': {'n': 9, 'automatic_em': 0, 'manual_em': 0}, 'cross': {'n': 6, 'automatic_em': 0, 'manual_em': 0}, 'distractor': {'n': 3, 'automatic_em': 0, 'manual_em': 0}}
- evaluation_scope — HISTORICAL_DEVELOPMENT_REPLAY
- performance — {'checkpoint_bytes': {'b9db7c29-e6a7-4489-b8cf-96d236e969fe': 120453153, 'bc3bfb98-7988-440d-b5d3-731760fc96dc': 127795004, 'ee7419d9-5894-42b4-883b-897c57f49d93': 122550783}, 'serialized_working_state_bytes': 370798940, 'mean_read_all_seconds': 2.763449153208313, 'mean_query_seconds': 10.032065181749957, 'two_cell_fusion_seconds': 3.9685487001538275, 'peak_gpu_bytes': 3512065536, 'peak_query_working_gpu_bytes': 396692992, 'generation_tokens_per_second': 3.303086491062181, 'queries_per_second': 0.09968037307205412}
