# Team 2 — priority research register (2026-12-09)
Research only; no release approval. Team 2 owns 01–06, 15–18 only. No private application code, private recordings, secrets or model weights in this public repository. Standard public CPU runners only; two concurrent Team 2 jobs maximum, 40-minute timeout. Independent product acceptance remains blocked.
## Current runs
- Run 48378119420: https://github.com/ineklemihribanse-design/WordQuest-ResearchLab/actions/runs/48378119420
  - Intent job 148568341934 completed: CLINC150 (CC BY 3.0), 14970 fit, 3085 calibration, 5477 development after exact normalized text dedup. Two model variants, three seeds; identical outcomes across seeds. Word ngrams: dev TP 3431, FP 160, FN 1046, precision .955444, recall .766361, 72/1000 OOS false accepts. Character ngrams: TP 3836, FP 273, FN 641, precision .933560, recall .856824, 111/1000 OOS false accepts. Word candidate meets generic dev precision target but not product gate; character candidate misses precision target. No student-domain acceptance.
  - Speech job 148568342504 failed at metadata license assertion (upstream license is a list); four self-tests passed, no inference results. Fixed in e35bfc0d3eebcc66c520ebdfb45cee08c5c00a9c without disabling license guard.
- Run 48378658598: https://github.com/ineklemihribanse-design/WordQuest-ResearchLab/actions/runs/48378658598 ; speech and endpoint running, voice queued at observation. No claimed metrics before logs are verified.
## 30 priorities, ordered approximately by technical dependency within each motor
| ID | Motor | Experiment | Status |
|---|---|---|---|
| 01a | AudioIO | AudioRecord vs AAudio/Oboe capture p95 | BLOCKED_DEVICE |
| 01b | AudioIO | 20 ms to 32 ms framing and stale generation stress | Existing local fixture; runtime pending |
| 01c | AudioIO | 60-min duplex, route change, lifecycle | BLOCKED_DEVICE |
| 02a | AudioQuality | AEC3 vs hardware AEC on paired room data | Data/device/runtime pending |
| 02b | AudioQuality | Double-talk speech preservation | Real paired labels pending |
| 02c | AudioQuality | RNNoise/DeepFilterNet ASR downstream ablation | Dependency/data pending |
| 03a | VAD | WebRTC vs Silero on native read audio + noise | Run 48378658598 |
| 03b | VAD | Thresholds chosen only on disjoint calibration speakers | Run 48378658598; weak region labels |
| 03c | VAD | Real speech/non-speech boundaries, echo/music F1 | Human frame gold pending |
| 04a | TurnManager | Smart Turn v3.1 vs v3.2 CPU | Run 48378658598; publisher test |
| 04b | TurnManager | Natural learner pauses and filler subgroup | Learner gold pending |
| 04c | TurnManager | Barge-in detection and physical playback stop | BLOCKED_DEVICE |
| 05a | ASR | Whisper Tiny/Base INT8 beam 1/5 | Run 48378658598 |
| 05b | ASR | Clean/noisy read WER and silence hallucination | Run 48378658598 |
| 05c | ASR | L2 verbatim transcripts, selective streaming, conditional LoRA | Licensed actual transcript pending |
| 06a | Intent | Word ngram logistic regression + OOS | Completed generic development |
| 06b | Intent | Character ngram alternative + OOS | Completed; precision below target |
| 06c | Intent | Learner-specific intents and calibrated reject | Human teacher-labelled examples pending |
| 15a | Grammar | Precision-first ERRANT annotated learner edits | Commercial-use rights and labels pending |
| 15b | Grammar | Clean, dialect, fragment and ASR corruption hard negatives | Teacher review pending |
| 15c | Grammar | Rule vs compact GEC model, conditional adaptation | Model/data pending |
| 16a | Lena | Small LLM vs structured teacher response baseline | Model and rubric pending |
| 16b | Lena | CEFR adaptation and evidence-constrained feedback | Teacher review pending |
| 16c | Lena | Conditional QLoRA on approved teacher dialogue | No adequate labelled data; no paid GPU |
| 17a | Learning | FSRS vs HLR chronological log-loss and Brier | Eligible review logs pending |
| 17b | Learning | Idempotent, verified-only memory persistence | Local fixture exists; Android pending |
| 17c | Learning | 7/30-day recall prospective consented trial | Learner consent and follow-up pending |
| 18a | Voice | Kokoro four US/UK voices, 3 speeds | Run 48378658598 queued at observation |
| 18b | Voice | First chunk p95 and real-time factor | Run 48378658598 queued at observation |
| 18c | Voice | Blind human MOS, mobile quantization and cancellation | Human ratings/device pending |
## Reproduce
Use workflow file .github/workflows/team2-real-voice-pilot.yml and scripts voice_real_pilot.py, endpoint_voice_pilot.py, voice_real_config.json. Earlier intent run is pinned to commit f048ea76eb93c0e771e6f4c9c9bac992e70b3c06; current follow-up to 2aeba101adf9b5627cedf463a72c069636f9de0f. Logs include package freeze, model/data revision and hashes, aggregate metrics; no raw samples or exported weights. LibriSpeech read transcripts do not establish verbatim L2 WER; VAD labels are weak speech-region labels; Smart Turn publisher test may overlap model evaluation and has no speaker IDs. No model activation.
## Sources
- LibriSpeech https://openslr.org/12/ ; CC BY 4.0.
- CLINC150 Larson et al. https://github.com/clinc/oos-eval ; CC BY 3.0.
- Smart Turn https://github.com/pipecat-ai/smart-turn ; BSD-2-Clause, publisher test CC BY 4.0.
- Whisper https://huggingface.co/Systran/faster-whisper-base.en ; MIT.
- Kokoro https://huggingface.co/hexgrad/Kokoro-82M ; Apache 2.0, voice files from pinned upstream model revision only.
