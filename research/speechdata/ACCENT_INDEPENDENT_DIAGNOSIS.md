# SpeechLab: accent-independent diagnosis contract

Decision (2026-12-07): The acoustic motor evaluates what is actually pronounced, regardless of a learner's first language. Turkish-language coaching and common Turkish learner difficulties are teaching resources, not acoustic priors or release requirements.

- Preserve O, A, B and C; evaluate them on diverse speakers with human-observed phone labels. Do not use native language or nationality as a prediction input or as a reason to raise an error probability.
- Keep observed phone identification separate from comparison against accepted pronunciations of the reference. Permit legitimate variants and allophones, including selected US/UK reference alternatives; do not treat a valid accent as a defect.
- Report substitution, deletion, insertion, and uncertain alignment separately. If acoustic evidence is inadequate, abstain; absence of a detected error does not establish correctness.
- Primary metrics: exact error precision, recall, clean-position false alert rate, coverage, phone identity, and real-device execution. Speaker-disjoint validation; report subgroup robustness when metadata and sample size permit, but no Turkish-only prerequisite.
- Feedback uses a verified expected/observed pair and optional selected explanation language. Common learner errors may determine exercise recommendations, never a diagnosis.
- Never claim 80–90% maturity from synthetic tests or unverified automatic labels.

## Coaching examples (Turkish UI)
These examples are conditional on verified acoustic evidence; they do not imply that all Turkish learners make these errors.

| Expected | Observed | Example corrective prompt |
|---|---|---|
| θ | t | Dil ucunu dişlerinin arasına hafifçe yaklaştır, havayı kesmeden geçir. |
| ð | d | Dil ucunu dişlerine yaklaştır, hava akışını ve ses teli titreşimini sürdür. |
| w | v | Dudaklarını yuvarla; üst dişlerin alt dudağa değmesin. |
| ŋ | n | Dil ucunu değil, dilinin arka kısmını damağına yaklaştır. |
| æ | ɛ | Çeneni biraz daha aç; dilini önde tut. |
| ɪ | i | Dilini biraz gevşet ve alçalt; yalnızca süreyi değiştirme. |
| d | t | Kelime sonundaki seslilik ve önceki ünlünün süresine dikkat et; zorla patlatma yapma. |

Research on Turkish learner pronunciation (exercise selection and coaching only):
- https://eric.ed.gov/?id=EJ1250556
- https://dergipark.org.tr/en/pub/jltl/article/240613
- https://dergipark.org.tr/en/pub/iejes/article/594715
- https://eric.ed.gov/?id=EJ1333914

This is a development contract, not an implemented or validated runtime feature.
