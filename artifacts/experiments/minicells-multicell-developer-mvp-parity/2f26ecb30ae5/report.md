# MiniCells Multi-Cell Developer MVP

**PASS**

Three native Cells were independently written, queried and restored in a fresh process.

Review ranking, rejection, cardinality, candidate probability and free generation separately.

## Historical development replay metrics

- candidate_probability — {'single': {'n': 9, 'base_correct': 1, 'oracle_correct': 8, 'mean_margin_delta': 5.182639143691631}, 'cross': {'n': 6, 'base_correct': 0, 'oracle_correct': 1, 'mean_margin_delta': 8.678568143533388}, 'distractor': {'n': 3, 'base_correct': 0, 'oracle_correct': 3, 'mean_margin_delta': 8.054098878831914}}
- retrieval — {'auroc': 0.6927083333333334, 'pairwise_accuracy': 0.7777777777777778, 'pairwise_comparisons': 36, 'recall_at_1': 0.7222222222222222, 'recall_at_2': 0.8611111111111112, 'full_coverage_at_2': 0.8333333333333334, 'mrr': 0.8425925925925926, 'n': 18, 'score_distribution': {'relevant': {'n': 24, 'minimum': -0.9047805666923523, 'maximum': -0.8764079809188843, 'mean': -0.8924603164196014}, 'other': {'n': 48, 'minimum': -0.9069198966026306, 'maximum': -0.8749873042106628, 'mean': -0.8962619577844938}}}
- selection — {'exact': 0.3333333333333333, 'no_answer_rejection': 0.16666666666666666, 'no_answer_false_acceptance': 0.8333333333333334, 'n': 24, 'positive_n': 18, 'no_answer_n': 6, 'answerable_acceptance': 0.6666666666666666, 'cardinality_exact_when_accepted': 0.6666666666666666}
- composition — {'n': 6, 'automatic_em': 0, 'manual_em': 0}
- generation — {'single': {'n': 9, 'automatic_em': 0, 'manual_em': 0}, 'cross': {'n': 6, 'automatic_em': 0, 'manual_em': 0}, 'distractor': {'n': 3, 'automatic_em': 0, 'manual_em': 0}}
- evaluation_scope — HISTORICAL_DEVELOPMENT_REPLAY
- development_retrieval — {'auroc': 0.8428819444444444, 'pairwise_accuracy': 1.0, 'pairwise_comparisons': 36, 'recall_at_1': 1, 'recall_at_2': 1.0, 'full_coverage_at_2': 1, 'mrr': 1.0, 'n': 18, 'score_distribution': {'relevant': {'n': 24, 'minimum': -0.899917483329773, 'maximum': -0.8781740069389343, 'mean': -0.8875012795130411}, 'other': {'n': 48, 'minimum': -0.9065284132957458, 'maximum': -0.8823206424713135, 'mean': -0.8967106727262338}}}
- performance — {'checkpoint_bytes': {'14ff2d60-9957-4309-9b97-04d51abb4882': 122550783, 'df34c5d9-55ae-45d8-b967-0fa9ab2c6da8': 127795004, 'ee1ec82f-0fe2-4c45-a98d-c96a13869d4f': 120453153}, 'serialized_working_state_bytes': 370798940, 'mean_read_all_seconds': 2.9004945992916427, 'mean_query_seconds': 10.793158347249985, 'two_cell_fusion_seconds': 4.149681130230427, 'peak_gpu_bytes': 3512065536, 'peak_query_working_gpu_bytes': 396692992, 'generation_tokens_per_second': 3.041925840746103, 'queries_per_second': 0.09265128591899074}
