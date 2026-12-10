# V7 bottleneck program — Team 2, research only

Start with frozen V6 references (run 48478087893). The workflow's first stage verifies source revisions and declared licenses; declared metadata is not a blanket clearance of component rights. Smart Turn v3.1 train is the first bounded CC BY 4.0 intake. The public pilot consumes only a pinned upstream training shard. The private mirror is append-only and checksum verified. Never expose private data or credentials in logs. Do not train on official test sets.

| Order | Track | Required work | Status / dependency |
|---|---|---|---|
| 1 | Data | Catalog Easy Turn train/test/model, Smart Turn model/train/test, EdAcc, Nyra, DisfluencySpeech, Parakeet; REALEC and RoCS manual provenance | Implemented metadata check; Smart Turn shard intake only |
| 2a | Turn | Binary acoustic source-group holdout baseline | Implemented pilot; not four-class or speaker holdout |
| 2b | Turn | Easy Turn four-state frozen model and independent evaluation; Smart Turn frozen model comparison | Pending model input adapter, component rights and disjoint benchmark |
| 2c | Speech | Parakeet 0.6B v3 vs existing ASR; verbatim and normalized streams separately; Nyra vWER/iWER, EdAcc accent WER | Pending pinned model adapter and benchmark rights; Nyra source is Switchboard-derived |
| 2d | Grammar | REALEC permitted export, 12 error specialists, correct-sentence negatives, edit validation, grouped split | Pending export and human-labeled gold; share-alike compliance |
| 2e | Intent | Hierarchical multi-label, OOS rejection, Turkish/English and mixed requests | Pending human-labeled disjoint cohort |
| 2f | VAD / quality | Silero, WebRTC, WavLM, echo and quality dimensions; confidence calibration using ASR errors | Pending real duplex recordings and comparable split |
| 3 | Turn advanced | WavLM+GRU, E5+GRU, causal Transformer, 250/500/1000/2000 ms prediction, RoCS approach, adaptive waiting | Depends on 2b and validated turn timestamps |
| 4 | Evaluation | Speaker/session and sentence-family separation, deduplication, per-class precision/recall, calibration, latency, group metrics and frozen independent test | Depends on validated cohorts |
| 5 | Optimization | Teacher/student distillation, quantization, memory and latency checks; no degradation accepted without review | Depends on evaluation |
| 6 | Lena integration | Original transcript preserved; confidence-based correction abstention; barge-in, echo, session state, device tests | Depends on selected models; no automatic merge into app |
| 7 | Acceptance | Real consenting learner gold, Android phone/tablet, independent expert review | Human/device evidence required |

Targets (not observed performance): Grammar precision 95% with recall/coverage gate; turn accuracy 90% with interruption and wait latency; Intent precision 95% with recall/OOS; VAD F1 97%; same-protocol student ASR deviation below 15%, then 10%. Report failures separately; do not claim a gate from synthetic or train-domain pilot.

Resource policy: no unrestricted 97.3 GB Easy Turn archive download in hosted runner, no blind corpus redistribution, no release or Android build. Use a dedicated storage/GPU runner for large downloads after provenance review; avoid duplicate downloads where possible. Preserve source license text and attribution. Keep checkpoints and aggregate metrics in approved research storage after licensing review. Existing Team 1 jobs and application release branch remain untouched. Only implemented jobs execute automatically; pending tracks must be implemented and validated before activation.
