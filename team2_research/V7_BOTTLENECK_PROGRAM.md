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


## 2026-12-10 — execution and evidence update
- Run 48483117086: 24-shard GRU did not pass the gate; 6 verified Smart Turn v3.1 train shards (2.85 GB) mirrored to private HF. No test mirroring.
- Run 48503527063: official MASSIVE S3 intake succeeded (22,599 train / 3,925 dev; 60 classes); TF-IDF accuracy 80.28%, E5 frozen encoder head accuracy 82.98%, macro F1 80.09%. General assistant domain only. Smart Turn v3.2 frozen test 3,000 records, balanced accuracy 93.47%, false complete 8.01%, p95 73.89 ms; Turkish records synthetic. Lapsus lexical detection and all five specialists failed quality gates.
- Run 48504084052: contextual RoBERTa heads and adult learner Parakeet comparison in progress at update. No claim of quality.
- Workflow team2-v7-pretrained-acoustic.yml: exact preceding run completion triggers Whisper and WavLM frozen encoder heads, bounded eight-shard train-pool experiment; no weights export, no causal or four-state claim.
- Workflow team2-v7-correction-quality.yml: triggers on acoustic workflow completion. Three parallel jobs: GECToR-inspired fit-only edit proposals + clean n-gram/context validator (exact normalized synthetic correction), DNSMOS P.835 with public LibriSpeech speaker-disjoint ASR risk calibration, metadata-only next-source audit. Registered, not yet executed. No product gate.
- Easy Turn checkpoint is 3.45 GB on HF and upstream decode requires GPU. Archive train 97.3 GB, component provenance (including Emilia/voice reference rights) needs review; no blind download or unsafe pickle. Test 800 English/Chinese examples; do not train on it. Next: pin code/dependencies, verify checkpoint SHA, inspect allowed tensor-only loader and GPU capacity; then frozen four-class evaluation.
- CoEdIT and C4_200M: verify underlying component licenses before commercial training or redistribution. GEC model cards alone are not sufficient. Lapsus synthetic correction is interim research. Human learner correction gold remains mandatory.
- FLEURS-VAD-102: locate official human time annotations and their license, evaluate without training on the test set. DNSMOS ASR risk is not human quality or accent fairness proof.
- VAP / causal transformer / multi-horizon: require real dual channel timestamped data with provenance and causal feature checks. Do not report frozen observed-window encoders as predictive streaming models.
- Distillation, quantization, Lena integration and Android acceptance remain dependent on independent quality evidence; no application changes.
