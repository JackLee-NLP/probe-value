# Threshold Horizon2Planner Synthetic Validation

- Overall: **PASS**

| Test | Passed | Observed |
|---|---|---|
| high_information_low_cost_probe | True | `q_pair` |
| zero_information_probe | True | `edit_A` |
| excessive_probe_opportunity_cost | True | `edit_A` |
| observation_changes_best_edit | True | `{'before': 'A', 'after': 'B'}` |
| observation_does_not_change_ranking | True | `{'before': 'A', 'after': 'A'}` |
| threshold_lookahead_differs_from_threshold_myopic | True | `{'horizon2': 'q_pair', 'myopic': 'edit_safe'}` |
