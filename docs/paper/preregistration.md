# Pre-Registration Protocol: Cross-Tunnel External Evaluation and Main-Thesis Switching Rules

- **Status**: Pre-evaluation freeze (Step P0-0, prior to running any model inference on Tunnel A / Tunnel C)
- **Target Dataset**: `TACK-project/TACK_Tunnel_Data` (HuggingFace fixed revision `352da6d82b7d2fb2097ffb93baab2ddbdce820b8`), Tunnel A (`TA_*`) and Tunnel C (`TC_*`) complete 12-camera groups (`ABCDEFGHILMN`, 100 groups total: expected 81 positive, 19 negative)
- **External Manifest SHA256**: `91b16315533f6ea23a842ede980817a1319e8986cd8178c6a851462da9e196d9`
- **P0-1 Audit Snapshot**: 100 complete 12-camera groups (37 Tunnel A, 63 Tunnel C; 31/6 and 50/13 positive/negative frames). Crack pixels occupy 0.1405% (A), 0.0873% (C), and 0.1069% (A+C). Among 19 pure-negative frames, 10 contain class 160 and 6 contain class 200; 1,611,480 class-160 pixels and 144,398 class-200 pixels occur in these frames. Image-pixel SHA256 duplicates against Tunnel B: 0 / 1,200.
- **P0-2 Near-Duplicate Snapshot**: Exact RGB duplicate pairs in Tunnel B: 0. Cross-split same-camera adjacent sequence pairs: 61, including 9 with frame-number gap <= 2. Top-15 cross-split minimum dHash distances: val-train 3, test-train 4, val-test 3; minimum RGB cosine similarities: 0.9402, 0.9172, 0.8967.
- **Prior Exposure Disclosure**: Tunnel A/C stitched frames were previously used for legacy dynamic-window stress testing (`docs/legacy/dynamic_window_results.md`), but were never used for training, hyperparameter tuning, threshold calibration, or architecture selection of Stage 1 `v10_oof` or Stage 2 `CrackHybridUNet v4_oof`.

---

## 1. Frozen Operating Points (Zero Modification for Zero-Shot Evaluation)

- **Stage 1 Checkpoint**: `outputs/runs/stage1/cross_camera_ranker_v10_oof/best.pt`
  - Calibrated Platt parameters & operating point frozen from Tunnel B OOF: `prob_threshold = 0.30`, `gap = 5.0`, `gap_mode = "first"`, `max_cameras = 6`, zero-camera skipping enabled.
- **Stage 2 Checkpoint**: `outputs/runs/stage2/stage2_crack_hybrid_v4_oof/best.pt`
  - Frozen OOF-calibrated pixel threshold (`0.40`) and tile threshold (`0.10`) from `outputs/runs/stage2/stage2_crack_hybrid_v4_oof/metrics.json`.
- **Stage 2 Historical Checkpoints for C2 Switching-Condition Verification (P0-4)**:
  - All 6 existing Tunnel-B checkpoints evaluated with their existing frozen Tunnel-B thresholds without re-tuning on A/C.

## 2. Primary and Secondary Metrics

- **Primary Metrics**:
  1. Frame-aggregated pixel micro-Dice (unselected positive camera pixels count strictly as False Negatives).
  2. Candidate crack pixel coverage (fraction of total GT crack pixels covered by selected cameras).
  3. Missed positive frames count (`covered_crack_pixels == 0` among positive frames).
  4. Pure-negative frame zero-camera skip rate (`selected_cameras == 0` among frames with 0 crack pixels).
  5. Negative-frame False Positive Rate (`Neg-FPR`): primary definition = fraction of pure-negative frames with at least one predicted connected component of area `>= 50 px` (secondary definition: `>= 1 px`, reported alongside; stratified by presence of class 160/200 distractors).
- **Secondary Metrics**: Pixel IoU, clDice (skeleton-preserving topology metric), 2-px tolerance F1, per-frame macro-Dice, mean selected cameras per frame, and GPU-only inference latency (ms/frame).
- **Statistical Inference**: Paired frame-level bootstrap with `B = 10,000` resamples (fixed seed `20261214`), reporting 95% percentile confidence intervals for all metric differences.

## 3. Pre-Registered Domain Robustness vs. Collapse Criteria (on Tunnel A/C Zero-Shot)

- **Robust Criterion** (all must hold simultaneously):
  - `Dice(v10_gate) >= Dice(full_12_cam) - 1.0 pp`
  - Candidate pixel coverage `>= 85.0%`
  - Missed positive frames `<= 5 / 81`
  - Pure-negative zero-camera skip rate `>= 10 / 19`
- **Collapse Criterion** (triggers P2 three-layer diagnosis, LOTO, and target-domain annotation-budget curve if any holds):
  - Candidate pixel coverage `< 70.0%`, OR
  - Missed positive frames `> 10 / 81`, OR
  - `Dice(v10_gate) < Dice(full_12_cam) - 3.0 pp`
- **Intermediate Regime**: Neither fully robust nor collapsed — report honestly, diagnose calibration vs. ranking drift (R1), and evaluate targeted mitigation separately from the frozen zero-shot benchmark.

## 4. Pre-Registered Main-Thesis Switching Rules (Stage 1 Gating vs. Stage 2 Self-Tile Gating)

Compare `v10_gate + v4` against `full_12_cam + v4 (with v4 calibrated tile_head gating enabled)` across Tunnel B-val, B-test, Tunnel A, and Tunnel C:

1. **Branch A (Cross-Camera Accuracy Advantage)**: If `Dice(v10_gate) - Dice(full_tile_gate) >= +1.0 pp` with 95% bootstrap CI strictly above `0` on at least two evaluation domains (including at least one external tunnel or B-val/B-test), retain **C1** as *"cross-view camera context provides false-positive suppression beyond single-tile self-gating"* alongside **C2** and **C3**.
2. **Branch B (Parity Accuracy, Computation Savings + Zero-Skip)**: If the 95% bootstrap CI of `Dice(v10_gate) - Dice(full_tile_gate)` crosses `0`, elevate **C2 (exact accuracy/compute switching conditions)** to Primary Contribution 1, and frame **C1** accurately as *"achieving statistically indistinguishable segmentation accuracy while skipping `(12 - k_bar)/12` of Stage 2 computation and enabling frame-level zero-camera skipping."*
3. **Branch C (Stage 2 Self-Gating Superior)**: If `full_tile_gate` significantly outperforms `v10_gate` (95% CI strictly below `0`), position Stage 1 strictly as an optional compute-saving pre-filter bounded by the C2 switching threshold, and center the manuscript on **C2 + C3**.

No post-hoc modification of these rules is permitted after P0-3 results are observed.

---

## Addendum (Transparent Pre-Evaluation Checkpoint Typo Disclosure)

- **Observed Issue During Independent Audit**: Section 1 originally listed `best.pt` for both `cross_camera_ranker_v10_oof` and `stage2_crack_hybrid_v4_oof`. Inspection of the training code and artifacts (`scripts/stage1/train_cross_camera_ranker.py`, `oof_calibration.json`, and `camera_cascade_v10_p030_stage2_v4_oof_20261208.json`) shows that:
  1. `stage2_crack_hybrid_v4_oof` has no `best.pt` file; its official frozen checkpoint is `last_ema.pt`.
  2. `cross_camera_ranker_v10_oof/best.pt` is an unconverged early checkpoint from `epoch = 9`, whereas the 5-fold OOF Platt calibration (`scale=0.20236529`, `bias=-0.20949344`, OOF ECE `0.0137`) and all official Tunnel B reports were produced exclusively with `last_ema.pt` (`epoch = 65`).
- **Resolution**: For full transparency, the initial literal-text `best.pt` run is preserved as `outputs/reports/paper_p0/p0_3_external_zeroshot_bestpt_audit.json`. All formal P0-3, P0-4, and P0-5 evaluations use the matched frozen `last_ema.pt` weights for both Stage 1 (`v10_oof`) and Stage 2 (`v4_oof`), keeping all operating thresholds (`p >= 0.30, gap = 5.0, gap_mode = first, max_cameras = 6`; pixel `0.40`, tile `0.10`) and switching rules strictly unchanged.
