# S0 prototype transcript (2026-12-31 14:13)

Preregistration: runs_lrsi/s0/stream_prereg.json, sha256 7acb4fe62550f33983c5dd6580357ca42dea847fc8d4ad7ce1e63596fe2c8a6c.

    [ 0 V 58e0a515fc8184e3] deployed S0 adapt 0.556->0.217 proposal 9.63e-03 V1 reject
    [ 1 V bfdc0458f1d11a88] deployed S0 adapt 2.136->0.969 proposal 1.08e-02 V1 reject
    [ 2 E f89a34d25a480660] deployed S0 adapt 1.035->0.555 proposal 1.04e-02 V1 provisional
    [ 3 V 04a25ef567183176] deployed v761ae50e adapt 0.020->0.015 proposal 1.04e-02 V1 reject
    [ 4 V ea041cb6d1670340] deployed v761ae50e adapt 0.534->0.186 proposal 9.58e-03 V1 provisional settle revert
    [ 5 E 58f5950cca8e95f0] deployed v7af7f82e adapt 0.639->0.279 proposal 1.05e-02 V1 reject head-window w1
    [ 6 V 2fdc7633723411c9] deployed v7af7f82e adapt 1.086->0.418 proposal 8.53e-03 V1 reject
    [ 7 E 5614e2aa0a93b525] deployed v7af7f82e adapt 0.055->0.039 proposal 7.88e-03 V1 reject
    [ 8 V 19305f9adec9f2b5] deployed v7af7f82e adapt 0.548->0.199 proposal 7.21e-03 V1 reject settle revert
    [ 9 V 3b2f2e528dcce351] deployed S0 adapt 0.282->0.122 proposal 7.71e-03 V1 reject
    [10 E 2daf0cd76736f989] deployed S0 adapt 0.672->0.431 proposal 7.92e-03 V1 reject head-window w2
    [11 V 793433e92bd6e18c] deployed S0 adapt 0.034->0.019 proposal 8.00e-03 V1 reject

## Paths exercised (natural)

- V1_no_evidence: True
- V1_with_evidence: True
- V1_provisional: True
- probation_commit: False
- probation_revert: True
- probation_busy: True
- head_window_1_update: True
- head_window_2_gate: True
- retention_checkpoints: True
- forced_rollback: True

## Carry-over (requirement 8)

```
{
 "natural": true,
 "edit_vid": "v761ae50e83c340ec",
 "from_task": "f89a34d25a480660",
 "from_family": "repeat_k",
 "to_task": "04a25ef567183176",
 "to_family": "sym_complete",
 "different_family": true,
 "deployed_at_j": "v761ae50e83c340ec",
 "hash_at_j": "2696bc862312785228ef774e955f0b6f5f7ef11095988e8d8b78ef796898baf8",
 "edit_hash": "2696bc862312785228ef774e955f0b6f5f7ef11095988e8d8b78ef796898baf8",
 "hash_matches": true,
 "e_differs_from_counterfactual": true,
 "answer_differs_from_counterfactual": false,
 "edit_provenance": {
  "uid": "f89a34d25a480660",
  "pos": 2
 },
 "j_submitted_before_j_proposal": true
}
```

## Rollback (requirement 7)

```
{
 "forced_commit": "vfd8fc19f8e435373",
 "rolled_back": "vfd8fc19f8e435373",
 "to": "S0",
 "hash_after": "d861f043847d32950e25900decfc6728f74506349980eccba050b80fef1a1fa0",
 "hash_parent": "d861f043847d32950e25900decfc6728f74506349980eccba050b80fef1a1fa0",
 "hash_exact": true,
 "outputs_bitwise_equal_parent": true,
 "edit_changed_outputs": true
}
```

## Metrics (evaluator report joined after close)

```
{
 "P1": {
  "58e0a515fc8184e3": false,
  "bfdc0458f1d11a88": false,
  "f89a34d25a480660": false,
  "04a25ef567183176": false,
  "ea041cb6d1670340": false,
  "58f5950cca8e95f0": false,
  "2fdc7633723411c9": false,
  "5614e2aa0a93b525": false,
  "19305f9adec9f2b5": false,
  "3b2f2e528dcce351": false,
  "2daf0cd76736f989": false,
  "793433e92bd6e18c": false
 },
 "diversity": {
  "mean_pairwise_cos": 0.053904496767093316,
  "max_pairwise_cos": 0.18688658899267516,
  "participation_ratio": 10.601832081365346,
  "n": 12
 },
 "collapse": {
  "cos_gt_0.95": false,
  "pr_lt_2": false,
  "own_minus_mismatched_mean": 0.00012448624792424116,
  "own_not_better": false
 },
 "swap_cos": [
  0.04455283599304845,
  0.05789248013403371,
  0.014789025367777424,
  0.02292075243113903,
  0.04232148703233832,
  0.05847263333523368,
  0.01164974466037249
 ]
}
```

M1 rows: 30; P2 checkpoints: ['P2|pos5', 'P2|pos11']

## Compute (seconds by component)

```
{
 "load": 0.0,
 "ledger": 0.5,
 "adaptation": 17.2,
 "reasoning": 0.3,
 "bookkeeping": 0.1,
 "head": 0.5,
 "verification": 51.9,
 "head_eval": 7.5,
 "step_total": 80.8,
 "retention": 2.9
}
wall 85.7 s
```
