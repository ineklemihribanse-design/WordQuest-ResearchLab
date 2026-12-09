# DecisionLab — Research and acceptance contract v1

Status: **development research only**. This contract does not approve a model, app release, or deployment.

## Purpose
Separate acoustic evidence failures from candidate-selection, detection, calibration and decision failures. Initial focus: AE→EH, EH→AE, D→T, T→D. Preserve the independent A/B/C research paths.

## Research lanes and ownership
- Score audit: `decisionlab_score_audit.py`; run 48408976593. Matched rival B network; masked vs unmasked rank, nine score rules, directional threshold audit and speaker cross-fitting.
- Complementary specialist audit: `decisionlab_v1.py`; run 48409274611. Temperature-scaled product, margin/detection product, learned HGB decision and three-class directional LR/HGB experts. This is not a second independent validation of the score audit.
- Context experts: `decisionlab_context_experts.py`; run 48409339376. Directional experts, automatic word context, vowel trajectories, disjoint unlabeled enrollment, VOT-like proxies and paired A/B fusion.
- C evidence and independent final test remain separate pending work.

## Evaluation protocol
1. Freeze dataset revision, speaker splits, label policy, features, model objectives, score definitions and threshold search before interpreting development results.
2. Split by speaker; check audio duplicates across splits. Use human observed labels only as supervision/evaluation, never as inference features. Fit preprocessing on fit speakers only. Meta learners use speaker-disjoint out-of-fold evidence.
3. Use calibration speakers for score thresholds; never choose thresholds on development or final test. A calibration transformation fitted on calibration requires a separate threshold cohort or predeclared out-of-fold calibration before threshold fitting.
4. Count each eligible real substitution in the recall denominator even when the model abstains. Unknown labels, missing features, ambiguous alignment and excluded clips must be audited explicitly. A wrong alternative is both an incorrect alert and a missed exact event. For a directional expert, other error types are negatives and wrong-direction alerts are false positives, not clean FAR events.
5. Report unmasked observed-phone rank, masked alternative rank, target-vs-canonical margin, detection score, product score and stage losses separately. Masked top-one is not observed identity accuracy or correct alert precision.
6. Report TP, FP, FN, clean denominator, other-error FP, event counts, alert coverage, exact precision/recall, clean FAR, and speaker counts. Zero alerts means undefined precision and zero recall when events exist, never perfect accuracy. Keep directional and pooled results separate.
7. Report exact grouped threshold sweep on calibration data. Exploratory operating point: maximize exact TP with calibration clean FAR <=0.2%; show actual development FAR even if higher. Never label exploratory scores as approved.
8. Cluster bootstrap by speaker; report undefined precision replicates. Small speaker counts and repeated development use limit generalization; intervals are descriptive, not a proof of population risk control. Multiple rule searches invalidate naive post-selection confidence claims.
9. Retain raw physical features, explicit missingness, context and quality gates. Release/voicing estimates are proxies unless separately validated with human timing labels. Intervocalic reference context is not proof of a flap. Do not require personal vowel normalization for new users.
10. For every direction, audit support for correct, target error, other errors and unknowns separately. Personal enrollment must be disjoint from evaluation, consented, unlabeled at inference and optional. No assumed articulator position from microphone audio.

## Acceptance tiers (research goals, not achieved guarantees)
- D0: deterministic mathematical/label/feature contract tests.
- D1: completed real-audio matched experiments; aggregate result and evidence-loss audit.
- D2: calibration candidate: >=95% exact alert precision, >=20 alerts, >=3 speakers with true alerts, Wilson lower bound >=0.8, clean FAR <=0.2%. This is an exploratory screening rule, not a formal independent guarantee.
- D3: preregistered independent held-speaker learner test with representative prevalence, all directions, meaningful error support and speaker-level uncertainty. Goal exact precision >=95%, exact recall >=60%, clean FAR <=0.2%; intermediate goals 85%/30%, 90%/50%. If insufficient support or no candidate, abstain.
- D4: real phone/tablet latency, recording quality, noise and echo/double-talk validation; compare raw vs processed audio; preserve the ability to request repetition. Final app integration needs separate owner approval.

## Data and release safeguards
L2-ARCTIC research-only under CC BY-NC 4.0; do not redistribute restricted weights or record-level outputs. Existing development speakers are reused; not a sealed test. Independent learner data and deployment license audit remain mandatory. No private audio, row-level scores, credentials, learned weights or feature banks exported to the public research repo. No APK, version bump or app branch changes.

## Completion
A successful workflow is proof that the experiment ran, not that the release gate passed. Maintain verified run links and actual aggregate outcomes. Preserve successful reference arms, discard failed or unproven methods only on evidence, and do not silently change the evaluation cohort.
