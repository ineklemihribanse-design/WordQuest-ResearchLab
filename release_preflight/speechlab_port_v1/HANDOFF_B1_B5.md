# B1–B5 SpeechLab seçici aktarım — SOURCE_ONLY

Owner: SpeechLab quality team, WordQuestAI issue #43. Base d1092b5d2ddc77002a14b6a84f3bb5ee84898ceb. Combined snapshot tested e423b900f1ef0fd9c1b98354b8c18c9157c05495; newer A2 changes must be independently rechecked. Speech source 8e739d98217b970ef526fdcfca44dbed938a77b0. Old branch is 223 ahead / 609 behind; do not merge wholesale.

## B1 — delivered minimal module and host contract
Port only RecordingGate.java and SpeechLabSession.java into android-current/app/src/main/java/wordquest/speech/acousticlab/; SessionTest.java is a host test, not production. Preserve package namespace. Source blobs a0f634c1e2796b03cb09f52592dd34e8dfa3e484 and 7f6aa892bc6c26b3b8635acf860b023f7add6d6e. All three files at ResearchLab commit 028d878bb29f54b8e91faba26cb61efae566bffa. No Android/third-party imports in these two classes; Java 17; min26 compatible at source level. Original project code; distribution ownership to be confirmed by owner, no third-party weights in minimal module.
- Host requests RECORD_AUDIO on explicit tap, only while foreground. Create one SpeechLabSession per active profile/screen; permission callbacks must check current profile and lifecycle before calling start. Token >0 permits one bounded recording; 0 never starts capture.
- Android host (A1) owns AudioRecord, worker, permission and playback. PCM16 mono 16000 Hz, max128000 samples (8 s), wall deadline 10 s, bounded nonblocking reads; check initialization, actual sample rate and recording state. Use foreground and generation checks; explicit finish(token) before completion or sample cap. Timeout before cap => failed=true. Release recorder in finally; cancel wins, stop/release on background/back/profile change; never start another recorder until old worker releases. No auto recording or upload. Do not allow concurrent playback/capture.
- Call complete(token, pcm, actualRate, foreground, failed) on UI delivery after worker release. Worker must clear its input buffers when no longer needed; session retains at most 256000 bytes, defensive copies; host owns and clears playback copies. Host must stop/release playback on cancel/profile exit. No audio persistence, cloud or API key requirement. READY permits explicit playback(token); old/duplicate callback rejected. Cancellation clears internal PCM. No waveform classified as speech by this technical gate; background noise can pass.
- Reference IPA and existing US/UK playback through A2's existing WordIpa and OfflineAccentPlayer/ConversationAudio, don't change selected region. Unknown IPA remains unknown. UI can offer authored minimal pair/listening practice only. Do not add guessed IPA, correctness score or exact edit labels. A1/A3 port and connect UI separately; not integrated yet.

### Dependency inventory / excluded research artifacts
Old app/build.gradle uses speech-ort-bridge.aar and sherpa-onnx.aar, Kotlin stdlib 2.1.20, arm64 default, separate applicationId wordquest.speech.acousticlab.conversation; don't copy that manifest, build, launcher, version or ABI filter. Q4 phone model 175116796B SHA f151e16df4b8fa10650c03eb8908a3a0dddc8936171be23adce72f5ef059fb0e; trained model 356147202B SHA 1d358c5c4cc5922183cea2b91eb2b5afdc6065b943acdc2ab83efbba61a32a6c (BundledEngines.java declarations, not verified bytes). NativeWhisperEngine, NativeLenaEngine, ORT, Sherpa, Kokoro model, ASR assets and model ZIPs not necessary for B1. Their exact provenance, redistributable license incl model weights/voices, ABI/16KB, RAM and actual integrity must be independently verified before optional ports. Do not infer license from name or package. L2-ARCTIC-derived research not commercially released. No silent replacement of existing supported functionality; use existing app routes for present features, clearly mark unavailable experimental ones.

## B2 — delivered safe evidence policy
Session feedback only technical READY/RETRY/CANCELLED/PERMISSION_DENIED. READY is not a pronunciation correctness judgement. No exact error or numeric confidence. ReportEvidence.java prior branch includes uncertain wording but depends on ContrastPractice; don't port it wholesale. ContextLab V1 measured majority-error P84.08/R21.13, strict null, exact identity not validated; does not pass P95/R70/FAR.2. Research continues separately. Existing system ASR transcript remains editable text, not phoneme scoring. No Turkish-L1 claim.

## B3 — device acceptance matrix (not yet executed)
| Scenario | Expected | Observed |
|---|---|---|
| Permission denied | no record, clear text alternative | NOT_RUN |
| Permission granted after leaving | no stale start | NOT_RUN |
| Quiet or silent | retry, no correctness claim | NOT_RUN |
| Constant/clipped | retry | NOT_RUN |
| Noise-only | technical signal may pass; never exact diagnosis | NOT_RUN |
| Immediate finish <250ms | retry | NOT_RUN |
| 8 s limit | bounded automatic end | NOT_RUN |
| Wall timeout before cap | retry, release | NOT_RUN |
| Cancel during finish | no accepted old PCM | NOT_RUN |
| Back/background/profile switch | cancel, stop/release, no old playback | NOT_RUN |
| Repeated tap while worker active | no second recorder | NOT_RUN |
| Offline | local recording/replay/known IPA, no network request | NOT_RUN |
| Low RAM | no unbounded allocation, stop/retry on failure | NOT_RUN |
| US/UK | preserve selected reference, no substitution | NOT_RUN |
Phone/tablet, portrait/landscape; record candidate APK SHA, actual result, OS/model and logs without raw user audio or credentials.

## B4 — actual host results, not Android acceptance
Java source and test hashes identical to stored ResearchLab blobs. Local JDK21 javac --release 17 -d classes RecordingGate.java SpeechLabSession.java SessionTest.java ; java -cp classes wordquest.speech.acousticlab.SessionTest => SESSION_TEST_PASS=1697. Synthetic waveform tests (not natural speech recognition): permission/foreground, state combinations, lengths/rates, silence/DC/clipping, stale finish/complete, defensive copying. No Android lifecycle/audio implementation tested.
Independent exact combined e423b900f1ef0fd9c1b98354b8c18c9157c05495 WqLenaVoiceDraft.kt blob e4e22085d216410d3ed054083bb9c5175095987a reproduced locally, DraftAudit.kt blob 8348a3ba1255e326b6a2b7aacfaa515221c22aee. kotlinc WqLenaVoiceDraft.kt DraftAudit.kt -include-runtime -d audit.jar ; java -jar audit.jar => DRAFT_AUDIT_PASS=1152. Blank, whitespace, unicode, combined length boundaries. Only helper; latest A2 IPC, Android/Gradle and integrated candidate not tested.

## B5 — existing verified baseline and final gates
Baseline APK 1.0.252/266 SHA de8872b66b1c03c037c8901dfbba17813b29b305740c0a4ac83c2bdeebfe775b, signer SHA 29f9449cef86e511bb8256ca1db58580ff88dd1badd034ff79b81c6df662bce6, package com.kelimebulmacasi.a1.practice.fresh. Actual baseline run 48947673346 (18,046 OGG structure, 9,023 IPA entries, signature). Read-only verify_candidate_upgrade_v1.py 13 synthetic combined tests run 48948893481. Check latest candidate source SHA, owner-authorized versionCode greater than both actual installed versions and 266, exact signer, nondebug, package, SHA, assets. Model optional activation must be fail-closed with verified manifest, signed/hash-pinned contents, ABI and rights; no model included in this minimal port. No uninstall or clear data. Compare test profile/folders/words/progress/settings/history before and after in-place update; device tests and 5 direct delta checks per #43, no new signed APK verified. Source-only no build/CI/version/publish.
