# SpeechLab ↔ Lena bridge, v0.1 (research contract)
Team1 accepts Team2 issue #1 v0 direction, with explicit fail-closed rules below.
This is an interface agreement from Team1, pending Team2 review, not product approval.

## Transport and time
- Capture/render separate 16 kHz mono signed PCM16 little endian. 10/20 ms frames = 160/320 samples. No raw PCM in issue or CI logs.
- Session and utterance IDs ephemeral, no personal identifiers. Route changes reset stream/utterance and invalidate in-flight evidence. Sequence and start_sample contiguous per stream; a frame ends at start_sample+sample_count (half-open). Both streams share monotonic clock anchor; sample indices within each stream are not automatically AEC-aligned. No wall-clock latency inference.
- AudioLab supplies route, resample_version, discontinuity/dropped_samples, clipping, dropout, VAD, echo/double talk and AEC status. Quality classification is separate from pronunciation; unknown is not clean. Team2 selects and validates quality thresholds; Team1 never assumes missing quality is good.
- Decision spans use capture utterance-relative 16 kHz sample indices, not render timestamps. Deletion can use a zero-length anchor; insertion/substitution must have positive span. Convert ms = sample / 16, no rounding before boundary checks.

## Phone identity and safety
- Wire inventory ID `arpabet39-unstressed-v1` matches Team1 learner_boundary_experts.PHONES (39 labels AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH).
- Explicit versioned mappings only. IPA /iː/ and /ɪ/ can be presented by TeacherLab for IY and IH respectively, but Common Phone e, ɛ, r, ɹ or dialect variants must not be guessed or silently collapsed. Keep native source inventory metadata and separately validate any mapping. No stress or accent correctness inferred by this inventory.
- SUB expected/observed nonnull and different; DEL observed=null; INS expected=null; NONE/ABSTAIN carry no phone claim. NONE requires valid evaluated evidence, not absence of an alert. Unapproved or uncertain inference is ABSTAIN, not NONE.
- Decision identity includes session_id, utterance_id, reference_id, event_id and inventory_version. Require calibrated confidence, calibration_version, evidence_versions (model IDs and content hashes) and exact accepted policy ID. Trust only local independently validated release registry, never self-asserted approval in an incoming event. Production registry empty now.
- Stale/interrupted utterance or duplicate event discarded. Invalid or missing evidence yields abstain. TeacherLab cannot turn abstain into a correction or infer CEFR/grammar from this signal.
- Threshold target precision >= .95, recall >= .70, correct-speech protection >= .998 simultaneously on independent test; per-event coverage and scope reported. No current policy approved. No APK or version changes.
- Local research validator is in `shared_contract/speechlab_lena_v0.py`; tests in `shared_contract/test_speechlab_lena_v0.py`. Team2 may implement its adapter in team2_research without editing Team1 files; shared changes via issue #1.

## Evidence and lineage
- Common Phone CC0 pinned 3635a95a34c4d20337f30499e0d9ba0be30fdae3; 297118 automatically aligned segments, no human error labels: run 48790146463.
- MSWC CC BY 4.0 word identity only: run 48776034795.
- SpeechOcean762 CC BY 4.0, pin 06385584fad212b26134c656fdd3ccf9f093f33e, reused official dev test, narrow known substitution scope: run 48790287228.
- L2-ARCTIC CC BY-NC 4.0, pinned mirror 81b4ebae862d238ca58e0367d308b9787511e369, reused fixed speaker splits, natural sub/del/internal single ins; research only. No trained weights export or commercial use. V5 run 48847707931: 1244 matched clips; 196 unmatched. Dev 1044 sub,333 del,66 ins. Natural HGB top-1 sub 74.14%, top-5 93.97%; sub precision 62.5%, recall 2.87%, clean FAR .163%; del precision 70.31%, recall 13.51%, FAR .141%; ins precision 12.5%, recall 3.03%, FAR .119%. Calibration constrained frontier, not accepted policy. No independent final test.
- All fixtures are synthetic contract tests, not model quality evidence. No real identities, raw audio, credentials, or row-level corpus results.
