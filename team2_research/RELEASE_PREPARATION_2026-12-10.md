# Team 2 — fixed-candidate publication preparation (2026-12-10)

**State: BLOCKED FOR PUBLICATION.** This is an independent research APK, not WordQuest AI production. No main app changes, no production signing, no version change, no release creation, and no redistribution approval.

## Fixed research candidate
- Source: `d7f2ce1fe31e1d98b6a0f6de5125a90f44ad8828`
- [Debug APK build and artifact](https://github.com/ineklemihribanse-design/WordQuest-ResearchLab/actions/runs/48623317066)
- Artifact ID 16442597979; ZIP digest `sha256:0a985f055c3bf254a2fc6423532b56ce26aae325bcff05dcdcf49761ee1c6efb`. ZIP is not the APK digest. Verify ZIP and then the extracted APK using SHA256SUMS.txt and SOURCE_COMMIT.txt. Debug certificate is not production identity.
- [Owner-private GrammarLab import package](https://github.com/ineklemihribanse-design/WordQuest-ResearchLab/actions/runs/48623317123). Owner-approved private access only; never copy weights to public artifacts.
- Approx. 683 MiB debug APK. Artifact expiry: 2026-12-24 19:05:21 UTC. Do not treat an expired artifact as a distributable candidate.

## Physical device acceptance — not yet performed
Use an ARM64 phone and tablet; record model, Android version, app source SHA, actual APK SHA256, execution time and pass/fail for each item. Use non-sensitive, consented test audio; no identifiable audio or transcripts in public reports. Never uninstall an existing installation without explicit authorization.

| ID | Procedure | Required evidence |
|---|---|---|
| D01 | Install exact APK, cold start offline, restart | correct package, no crash, cold start ms |
| D02 | Deny microphone then grant; record, stop, cancel and repeat | no crash, accurate state, no microphone left active |
| D03 | Load valid WAV, then malformed/truncated WAV | success then clear rejection; no stale result |
| D04 | Analyze same PCM twice with Silero, Moonshine and Smart Turn | outputs and timings, reset behavior, no false claim of learner grade |
| D05 | Kokoro Nicole and Emma synthesize offline, then stop/restart | real audio, playback, interruption, latency |
| D06 | Import exact private GrammarLab ZIP; run ASCII reference fixture | successful checksum and token/ONNX fixture checks |
| D07 | Reject corrupted import, non-ASCII input and overlength input | prior valid package remains; explicit abstention |
| D08 | Rotation, background/foreground, repeated operations | no crash, ANR, lost lifecycle state or stale output |
| D09 | Measure peak process RSS, cold load, first inference and P95 | raw measurements per model/device; set budgets before product approval |
| D10 | Verify offline behavior and export to local picker | no unintended network dependence or sensitive log leakage |

## Quality and rights gates
- Confirm independent real learner cohorts, speaker/text leakage controls, consent and redistribution rights.
- VAD 0/10 dB injected-noise result is research only; test naturally noisy conversations.
- V8 intent accepted accuracy 94.87% overall, 94.40% Turkish; 95% gate not met.
- GrammarLab V8/V9 correction gates failed. No automatic learner correction; V10 comparison pending.
- Check bundled models, TTS voices, tokenizers, AARs and notices individually; license metadata alone does not prove redistribution permission.
- Assess actual device load on the bundled Sherpa v1.13.2; V8 separate static audit of v2.0.4 is not runtime evidence for this APK.
- Require signed exact production candidate and documented owner approval before any release. A successful CI job is not an approval.

## Read-only audit
`python team2_research/release_preflight.py` checks fixed workflow IDs, source SHA, required step conclusions and unexpired artifact metadata. The script intentionally always reports `release_eligible=false`. It does not download the 683 MiB artifact, inspect its bytes, access the private dataset or build an APK. A future candidate needs a separately reviewed evidence record and explicit approval.
