# Team 2 scaling and shared-source registry
2026-12-09. Development only; no app activation. Run 48387799251 (https://github.com/ineklemihribanse-design/WordQuest-ResearchLab/actions/runs/48387799251), fixed commit 197990d4f6df7427017d6b9d3210e3262e8516d0. Standard public CPU, at most two jobs, no paid GPU. Caps are objectives, not observed results.
## Executable lanes
- VAD: 512 -> 2048 -> 4096 fit utterances, up to 768 cal and 768 dev; five verified LibriSpeech train.100 shards. SGD incremental, split by speaker hash. Weak speech-region labels with synthetic noise; not genuine frame gold.
- ASR: up to 512 cal + 512 dev, per-speaker cap 40, Base.en INT8 + VAD. Native read transcript WER, not L2 verbatim. No ASR training.
- Turn: up to 500 real English complete + 500 incomplete from publisher v3.2 test; no training or independent speaker-disjoint claim. Prior evaluation reuse.
- One Parquet shard at a time; batches of 8 in stream_scale.py, file hash verification; no HTTP streaming claim. Local feature bank and local trusted SGD checkpoint bound to immutable inventory; resume with same preserved work directory. No checkpoint survives runner cleanup. Raw and per-utterance feature records not uploaded.
## Candidate sources
| Source | Scope | License/access and status |
|---|---|---|
| https://huggingface.co/datasets/openslr/librispeech_asr | ~1000 h read speech | CC BY 4.0, active bounded train.100 subset |
| https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train | endpoint training | CC BY 4.0; verify overlap, speaker/session metadata and provenance before fitting; do not train on publisher test |
| https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-test | endpoint evaluation | CC BY 4.0, active bounded publisher test |
| https://huggingface.co/datasets/AmazonScience/massive | >1M utterances across 52 languages | CC BY 4.0; generic intent, candidate, translation groups must not cross splits |
| https://github.com/clinc/oos-eval | generic intent / OOS | CC BY 3.0, prior real training |
| https://huggingface.co/datasets/grammarly/coedit | edit instructions | card Apache 2.0; unresolved upstream licensing chain, hold for review |
| https://huggingface.co/datasets/OpenAssistant/oasst1 | 161443 messages, 35 languages | Apache 2.0 card; screen provenance, PII, tree grouping, not teacher gold |
| https://huggingface.co/datasets/eth-nlped/mathdial | tutoring dialogue methods | CC BY 4.0 card, math not language teaching; check derived-source terms |
| https://huggingface.co/datasets/pharaouk/libritts_r | ~585h TTS/read speech | CC BY 4.0, candidate, no speaker cloning without specific consent |
| https://common-voice.github.io/common-voice-docs/en/datasets/ | diverse speakers; spontaneous collections | CC0 language datasets, current access via Mozilla Data Collective; verify terms and English spontaneous availability |
| https://huggingface.co/datasets/VoiceArena/Monsoon_en_IN_test | spontaneous Indian English | candidate CC BY 4.0 per leaderboard; review source card and test-only status |
| https://huggingface.co/datasets/mispeech/speechocean762 | learner pronunciation | CC BY 4.0 per OpenSLR; Team1 prior use, never independent holdout if consumed; reference prompt not actual transcript |
| https://github.com/tweddan/MRPL2_Corpus | 4500 utterances, 23 L2 speakers, 14 L1s, phone labels | CC BY 4.0 declared; Zenodo access restriction and exact version/consent must be checked, request lawful access; Team1 candidate |
| https://github.com/tweddan/MRP_Corpus | >7000 utterances, 29 native speakers | CC BY 4.0 declared; access and accepted pronunciation variants need review; Team1 candidate |
| https://psi.engr.tamu.edu/l2-arctic-corpus/ | learner phone labels | NC restriction; no commercial training without permission |
| https://huggingface.co/datasets/intronhealth/afrispeech-200 | accented speech | CC BY-NC-SA 4.0, gated; not approved |
| https://huggingface.co/datasets/open-spaced-repetition/FSRS-Anki-20k | retention logs | custom restricted license; no commercial use without permission |
## Shared bank proposal, not a change to Team1 contract
Follow diagnostic interface v1: source revision, license, consent scopes, pseudonymous namespaced speaker/session/recording identifiers, audio SHA-256, split, original prompt vs actual transcript kept distinct; 16kHz half-open sample offsets and explicit RAW/ENHANCED. Feature schema version, extraction model revision/hash, preprocessing revision, parent audio hash, and provenance required. This Team2 bank has recording/speaker/hash/split/sample count and weak-region features, and is local only; not a complete shared contract implementation. To share, agree with Team1 on a lawful private storage location and session/consent manifests, do not publish per-record acoustic features, raw audio, or model weights. No duplicate diagnostic training; no official sealed test opened. Team2's own unidentified 7GB HF repository is not used until exact repo ID and permissions are confirmed.
