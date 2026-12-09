# Team 2 — second 30-experiment register
2026-12-09. Public development only; no product gate passed. Workflow run https://github.com/ineklemihribanse-design/WordQuest-ResearchLab/actions/runs/48385394740 pinned at e243ef824ae27cbd907c16708e453f92e0f0e204. Six tracks, max two concurrent standard CPU jobs. The following entries are objectives, not 30 independent completed runs.
| ID | Objective | Run / limitation |
|---|---|---|
| 01 | PCM framing 10/20/32 ms | foundation; desktop synthetic |
| 02 | Linear echo reference cancellation | foundation; ideal synthetic FIR, not WebRTC AEC3 |
| 03 | Double-talk preservation | foundation; synthetic |
| 04 | Noise suppression | foundation; spectral subtraction on synthetic tone, not RNNoise/DeepFilterNet |
| 05 | WebRTC VAD baseline | speech; human read weak regions |
| 06 | Silero baseline | speech; same development cohort |
| 07 | AND VAD | speech; calibration speakers only threshold |
| 08 | Hysteresis VAD | speech |
| 09 | Disagreement-sensitive VAD | speech; not explicit noise estimator |
| 10 | Logistic decision VAD | speech; fitted on calibration speakers, tested on other speakers, no sealed evaluation |
| 11 | Smart Turn v3.1 | endpoint; publisher test, no speaker IDs |
| 12 | Smart Turn v3.2 | endpoint; same source |
| 13 | Consensus decision | endpoint; same source |
| 14 | ASR hard-negative hallucination baseline | speech; synthetic nonspeech |
| 15 | ASR VAD-filtered hard negatives and read WER | speech |
| 16 | Tiny/Base selective cascade | speech; estimated serial compute only |
| 17 | Verbatim spontaneous L2 ASR | BLOCKED: approved human verbatim data absent |
| 18 | Sparse intent baseline | intent; CLINC150 generic |
| 19 | Combined word/char features | intent; CLINC150 generic |
| 20 | Frozen MiniLM + trained classifier | intent; CLINC150 generic, not learner-specific |
| 21 | Grammar rules | foundation; narrow authored subject agreement |
| 22 | Small agreement classifier | foundation; authored disjoint vocabulary/template fixtures |
| 23 | Grammar LLM classifier | teacher; tiny authored fixture |
| 24 | Baseline vs evidence-aware teacher prompt | teacher; Qwen local inference, no teacher rating |
| 25 | CEFR response length proxy | teacher; authored A1/B2 examples, not CEFR validity |
| 26 | WAIT and unsupported correction phrase checks | teacher; lexical safety proxy only |
| 27 | Retention algorithm comparison | foundation; fixed exponential vs fitted HLR on simulated data; FSRS and real logs still pending |
| 28 | Idempotent verified-only SQLite memory | foundation; local fixture |
| 29 | Kokoro four voices / 3 speeds | voice; preflight full snapshot, aggregate outputs |
| 30 | Kokoro first chunk latency / RTF | voice; desktop CPU only, no MOS |
## Fixes
- Smart Turn accepts ISO-639-3 eng and left-pads short audio according to upstream. Models pinned to f766f81d3cfdf7737ac64aad813d91bbfd56bf93.
- Kokoro resolves official main once, logs exact revision, verifies all six required assets and each hash before use. No audio/weights exported.
- Reuse of the earlier LibriSpeech cohort is regression/development only. The new VAD fusion thresholds and ASR escalation are not independent acceptance.
## Still blocked
Real Android capture, route changes, barge-in physical stop, AEC3/RNNoise/DeepFilterNet on approved human audio, spontaneous L2 verbatim data, teacher-validated grammar and pedagogy, actual FSRS comparison and retention trial, human MOS and device tests. No public private app code, recording, secret or restricted weight uploads. No APK build or version change.
