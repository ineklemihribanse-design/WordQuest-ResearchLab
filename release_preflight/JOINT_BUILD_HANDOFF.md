# Joint research APK handoff — build preparation closeout

Status: technical preparation complete for the eight inventoried research assets,
NOT approval to build, distribute or publish. Production remains NO-GO.
Research Android package com.wordquest.speechlab.research, version 0.1-research
(code 1), minSdk26, target35, arm64-v8a/x86_64. Production WordQuestAI
release-current observed head d1092b5d2ddc77002a14b6a84f3bb5ee84898ceb
(read-only snapshot, recheck before any future production work).
Do not mix the Mobile Release Center, research or production signatures.

## Verified historical aggregate package evidence (Linux x86_64 / JVM)

Asset | run | job | temporary ZIP bytes | SHA256
---|---|---|---:|---
HuBERT INT8 | 48876247153 | 150305629307 | 121935306 | a91ee1c8269c8705d659aa0aa15a3899cccf99d7fe9537b89a3f1a0042745533
Smart Turn | 48876247153 | 150305629838 | 8746020 | 70df56281d4afc466f45c6c78d88e0a3ee65e70abfb6f27beb0e1351fca8a181
Silero | 48876247153 | 150305629835 | 2206037 | e370abd0ef8705e5a7a2f953f74a224d290b7de8cf6ba3e6c63adcd9df922d1e
DNSMOS | 48876579036 | 150306781033 | 1177886 | 4b6aa544597277493a9bb08f8f23598f24b807bd013c06afd8fe8f7f05603b4f
Kokoro | 48876579036 | 150306780490 | 384200743 | 1cb9344439d9795bb2b3980477f8ad2ddc8d2d3ba7c10ffc9a4932a7364368d3
Moonshine | 48876579036 | 150306779978 | 123970628 | cccfb196b6ab74a50f0f7799b084e66477607636faed9606569dc94fe204e50b
StressLab | 48877706805 | 150310696000 | 2399 | c6faab367f16463cf94b35dbca3404b821e30d5391447c18589b65c22564cf1c
LanguageCore | 48877706805 | 150310695359 | 2174297 | 9cd5d21402c233cdc130323638abeb40a2ffbc5d652f9878d51b41b0dbc09e4d

Sum of temporary ZIP lengths is 644413316 bytes, not an actual APK size.
The ZIPs were temporary, not downloadable or approved for distribution.
Their hashes are historical experiment evidence, not stable reproducible
ZIP build hashes (timestamps can differ). Actual build hashes must be measured
again. All replay outputs equal; Moonshine same transcript, not measured WER.
StressLab speaker holdout accuracy 77.09%; intent accuracy 80.71%;
all six grammar gates false. No automatic grammar correction or diagnosis.

## Build handoff

1. Check current repo head, review diff and freeze the exact source for a
   separate owner-approved research build. Existing workflow:
   .github/workflows/android-lab-test-apk.yml. Do not trigger it automatically
   in preflight; it builds and uploads a research APK.
2. Before building, rights review must cover each upstream model, frontend,
   training data and dependency; keep restricted L2-ARCTIC specialists,
   local WavLM, unapproved DecisionLab/Lena and private GrammarLab out of
   automatic distribution. Use only approved-by-owner rights-cleared assets.
   The historical package tests DO NOT grant redistribution permission.
3. Re-run pinned prepare scripts, preserve notices, verify actual model hashes
   and numeric output, record full inventory. Use existing JVM tests,
   shared abstention contracts, and Android native dependency checks.
4. Inspect actual APK with aapt2/apksigner/zipalign, ELF PT_LOAD alignment and
   needed dependencies; verify package ID, signer, ABI, version and SHA256.
   A debug research APK is never a production upgrade. No production signer
   or credentials in research checkout. Do not claim 16KiB compatibility from
   a source configuration or ELF header check alone.
5. Device acceptance on phone/tablet with consent: install/startup, real
   microphone/playback, route/clock drift, dropout, interrupt, 60min run,
   RAM peak, battery, temperature, audible latency, background/resume.
   Record only aggregate evidence with exact APK hash. Production update
   requires independent acceptance, existing signer, monotonic version,
   rollback/backup and signed in-place data-retention regression.
6. If any gate missing, keep production NO-GO. Owner approval is required for
   actual build and later publication separately. No release secrets in chat.

## Shared scope
Team2's joint preflight 48874412878: 134/134 technical tests and 11/11
historical evidence checks, 0/48 product acceptance. Team1 Android
static 48874733071 10/10, inventory 48875909984 4/4.
Team2 ARM64 Linux candidate test is separate from Android.
Product blockers remain: independent quality acceptance, actual physical
runtime, source/model rights, signature and owner approval.
