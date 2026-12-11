"""Team1 producer for shared v0.1. Research only: raw model scores are not
calibrated probabilities; no approved policy exists. Never promote a candidate
to a user-facing correction. No raw audio or identity retained."""
from shared_contract.speechlab_lena_v0 import INVENTORY,PHONES,token,integer
def produce(*,session_id,utterance_id,reference_id,event_id,start_sample,end_sample,
            capture_samples,quality,kind,expected=None,observed=None):
    if not all(token(x) for x in (session_id,utterance_id,reference_id,event_id)):
        raise ValueError("invalid ephemeral identity")
    if not integer(capture_samples):raise ValueError("invalid capture extent")
    span=integer(start_sample) and integer(end_sample) and start_sample<=end_sample<=capture_samples
    shape=((kind=="sub" and expected in PHONES and observed in PHONES and expected!=observed)
        or (kind=="del" and expected in PHONES and observed is None)
        or (kind=="ins" and expected is None and observed in PHONES)
        or (kind=="none" and expected is None and observed is None))
    if not span or (kind!="del" and start_sample==end_sample):reason="invalid_span"
    elif quality!="good":reason="audio_quality_uncertain"
    elif not shape:reason="unmapped_or_invalid_phone"
    else:reason="research_policy_not_approved"
    # Only a neutral abstention crosses the teacher boundary. No raw score,
    # candidate phones, fabricated calibration ID, or asserted release gate.
    return dict(session_id=session_id,utterance_id=utterance_id,reference_id=reference_id,event_id=event_id,
        inventory_version=INVENTORY,event_type="abstain",expected_phone=None,observed_phone=None,
        start_sample=start_sample if span else 0,end_sample=end_sample if span else 0,
        confidence=None,calibration_version=None,evidence_versions={},policy_id=None,
        decision_status="abstained",reason=reason)
