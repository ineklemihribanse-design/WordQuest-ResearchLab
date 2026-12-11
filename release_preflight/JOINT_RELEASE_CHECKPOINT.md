# Joint mobile release preparation — research checkpoint 2026-12-11

This is a preflight, not owner approval, an APK build, or publication.
Production WordQuestAI release-current is read-only for this task. Its source is
a split base64 ZIP, not a normal Gradle checkout; restore and inspect in an
isolated environment before any approved update. Preserve package
com.kelimebulmacasi.a1.practice.fresh, existing production signing certificate,
monotonic version code, installed databases/preferences and the other developer's
changes. Never reuse the independent research app or release center signing key.
No force push, version bump, signing, APK upload or publication in this preflight.

## Evidence and boundaries

| Area | Verified research evidence | Release blocker / next action |
|---|---|---|
| Shared SpeechLab–Lena | 88 synthetic tests, run 48868540946; actual restored teacher adapter 48865386414 | Real Android lifecycle, microphone route, interruption and old-event discard |
| Natural phoneme diagnosis | 3599 source-pair inventory, run 48864447581; no strict policy | Independent held-out learner data, commercial training lineage, calibrated P>=95%, R>=70%, clean FAR<=0.2% for each supported event |
| AEC | run 48869535703 stable path improved deletion false alarms; changed path remains unsafe | Physical device calibration, route changes, double talk, dropout, no automatic trust in frozen linear or AEC3 |
| Teacher | artifact 16562574791, original-corpus adapter 1493488 bytes, verified restore | Non-template evaluation 48871308529; actual model runtime/ARM64 export, rights and real pedagogical tests |
| VAD/ASR/TTS | Existing research app contains pinned exploratory portable models | Device init, RAM, battery, audible latency; no claim of fully deployed new teacher or custom TTS |
| APK | research package com.wordquest.speechlab.research, 0.1-research code 1; ARM64/x86_64 | Fresh owner-approved test build and actual install; verify all ABI ELF dependencies, 16 KiB packaging, signer and exact APK SHA |
| Release Center | distinct com.wordquestai.releasecenter 0.3.1 code 4, separate signing/vault | Signed upgrade preserves encrypted vault; device toolchain acceptance |
| Production WordQuestAI | release-current branch exists; archived source restoration required | exact head and source/archive manifest, production signer and installed version verification; backup/upgrade regression before owner-approved publish |

## Work partition

Team 1: model export and input/output parity; separate substitution/deletion/insertion
evidence and abstain, rights manifest per model and dataset, independent acceptance.
Team 2: actual ARM64 teacher runtime/export, audio timestamps and route reset,
physical playback/capture, voice initialization and real latency. Shared: test app
build matrix, safe disabled-by-default model registry, device measurements and
release evidence review. Never label a simulated or CPU-only run a device test.

## Physical acceptance (not executed)

Phone and tablet, speaker / wired / Bluetooth, quiet / noise / echo, route change
and dropped frames. At least 60 minutes continuous use, RAM peak, battery,
temperature, microphone permission, background/resume, cancellation, audible
TTS latency. Test the update from the user's installed signed production version
without deleting their data. Capture aggregate metrics only, no raw user audio
or secrets in CI. Device model/OS and APK hash recorded locally with explicit consent.

This checkpoint is not the release gate itself. The companion preflight reads
the research Android source configuration and emits only aggregate blockers.
