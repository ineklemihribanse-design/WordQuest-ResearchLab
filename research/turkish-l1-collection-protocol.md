# Turkish-L1 English pronunciation collection protocol (experimental)

## Consent and storage

Collect only consenting adults (18+) who self-report Turkish as a first language. Participation is voluntary. Obtain explicit, documented permission for pronunciation research, model training and intended commercial use separately. Do not infer first language from names or accent. Recordings and signed consent documents must remain in access-controlled storage outside this public repository. Provide withdrawal contact and retention terms before recording. Do not upload voice clips, identifiers, signed documents or row-level metadata to public CI. Review applicable privacy requirements before collection; this is an engineering protocol, not legal approval.

## Speaker and prompt assignment

Target pilot: 60 adult speakers, expand to at least 150 as recruitment allows; cover A1–C1, devices, and varied Turkish regional backgrounds without inferring these attributes from speech. Use random pseudonymous IDs. Assign speakers before recording to 55% training / 20% validation / 25% held-out test by salted hash, and freeze the manifest. Do not move speakers or repeat test recordings for training. Also reserve unseen prompts and recording sessions. No forced accent imitation; record natural pronunciation.

## Prompt set (original text)

Each row is a prompt pair. Record the words separately in randomized order, then each in the same carrier "I said ___ again." Do not play a reference recording immediately before the first take. Natural first take and optional coached repeat must be recorded as distinct sessions; never label first takes as errors automatically.

| Target contrast | Words |
|---|---|
| IH/IY | ship / sheep |
| IH/IY | bit / beat |
| IH/IY | sit / seat |
| IH/IY | live / leave |
| AE/EH | bad / bed |
| AE/EH | pan / pen |
| AE/EH | man / men |
| AE/EH | bat / bet |
| UH/UW | full / fool |
| UH/UW | pull / pool |
| TH/T | three / tree |
| TH/T | thin / tin |
| TH/T | thank / tank |
| DH/D | then / den |
| DH/D | they / day |
| W/V | west / vest |
| W/V | wet / vet |
| W/V | wine / vine |
| R/L | right / light |
| R/L | road / load |
| R/L | rock / lock |
| F/V | fan / van |
| F/V | fine / vine |
| S/Z | sip / zip |
| S/Z | seal / zeal |
| P/B | pat / bat |
| P/B | pack / back |
| K/G | coat / goat |
| K/G | cap / gap |
| SH/CH | shop / chop |
| SH/CH | shin / chin |

Additional natural sentences (record without instructing any error):
- Three friends waited near the train station.
- Please leave the green sheet on the desk.
- We planned to spend the spring break abroad.
- The next train stops at the old bridge.
- I asked for a glass of cold water.
- She usually works late on Wednesday.
- Could you tell me where the library is?
- I wanted to call, but my phone was off.
- My brother bought fresh bread this morning.
- We watched the small birds fly over the field.

## Annotation and benchmark

Two independent trained annotators record the actual phone sequence (not merely the intended sequence), acceptable variants, confidence, timing when reliable, and an optional intelligibility rating. Third adjudicator resolves disagreements. Keep uncertain, unintelligible and unsupported inventory labels separate. Natural accent variants must not be considered errors solely because they differ from an American or British target. Never train on the assumption that every Turkish speaker makes the same mistakes.

Keep clean words, natural substitution, insertion and omission examples separate. Repeated phones with ambiguous edit positions are not localization ground truth. Test both prompted words and unseen sentences, track precision, recall, clean specificity, top-1 exact phone and position, calibration coverage, and speaker-clustered confidence intervals. Include counts for each class and each contrast. Do not approve deployment from zero alerts or tiny sample results.

## Intake manifest fields (private only)

`speaker_id, consent_record_id, adult_confirmed, self_reported_l1, commercial_training_permission, research_permission, split, session_id, prompt_id, audio_path, sha256, sample_rate, reference_text, actual_phone_sequence, annotator_1, annotator_2, adjudication_status, acceptable_variant, quality_status`

No real voice data is included. This protocol creates prompts and a benchmark design, not a collected dataset.
