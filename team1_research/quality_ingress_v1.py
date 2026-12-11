"""Proposed Team1 quality evidence ingress v1. No device validation or
calibrated quality policy exists. Reject incomplete, stale and unaligned input.
This adapter is not a quality classifier; it checks provenance and coverage.
"""
from dataclasses import dataclass
import math
from shared_contract.speechlab_lena_v0 import integer,token,digest
@dataclass(frozen=True)
class QualityContext:
    session_id:str
    utterance_id:str
    route:str
    resample_version:str
    clock_id:str
    capture_samples:int
    render_active:bool
@dataclass(frozen=True)
class QualityPolicy:
    # Trusted local only; the default registry is empty.
    producer_sha256:str
    min_snr_db:float
    max_clip_fraction:float
    max_alignment_error_samples:int
    independently_validated:bool=False
def finite(x):
    return type(x) in (int,float) and math.isfinite(x)
def inspect_quality(ctx,e,registry=None):
    def reject(reason):return dict(quality="unknown",reason=reason)
    if not isinstance(e,dict):return reject("missing_evidence")
    for k in ("session_id","utterance_id","route","resample_version","clock_id"):
        if not token(getattr(ctx,k)) or e.get(k)!=getattr(ctx,k):return reject("identity_or_clock_mismatch")
    if e.get("sample_rate")!=16000 or e.get("channels")!=1 or e.get("encoding")!="pcm16le":return reject("format_mismatch")
    n=ctx.capture_samples
    if not integer(n) or n==0 or e.get("start_sample")!=0 or e.get("end_sample")!=n:return reject("incomplete_capture_coverage")
    if type(ctx.render_active) is not bool or e.get("render_active") is not ctx.render_active:return reject("render_state_mismatch")
    if e.get("discontinuity") is not False or not integer(e.get("dropped_samples")) or e["dropped_samples"]!=0:
        return dict(quality="poor",reason="audio_discontinuity")
    clip=e.get("clip_fraction");snr=e.get("snr_db")
    if not finite(clip) or not 0<=clip<=1 or not finite(snr):return reject("invalid_quality_metrics")
    if e.get("vad_status")!="speech_present":return reject("speech_not_established")
    if e.get("echo_status") not in ("clear","present","unknown") or e.get("double_talk") not in ("clear","present","unknown"):
        return reject("invalid_echo_state")
    if e["echo_status"]!="clear" or e["double_talk"]!="clear":return reject("echo_or_double_talk_uncertain")
    if ctx.render_active:
        err=e.get("alignment_error_samples")
        if e.get("aec_status")!="aligned" or not integer(err) or e.get("render_clock_id")!=ctx.clock_id:
            return reject("aec_alignment_unknown")
    pid=e.get("quality_policy_id");sha=e.get("producer_sha256")
    if not token(pid) or not digest(sha):return reject("invalid_provenance")
    p=(registry or {}).get(pid)
    if not isinstance(p,QualityPolicy) or p.independently_validated is not True or p.producer_sha256!=sha:
        return reject("quality_policy_unvalidated")
    if not finite(p.min_snr_db) or not finite(p.max_clip_fraction) or not 0<=p.max_clip_fraction<=1 or not integer(p.max_alignment_error_samples):
        return reject("invalid_local_policy")
    if clip>p.max_clip_fraction or snr<p.min_snr_db:return dict(quality="poor",reason="quality_threshold")
    if ctx.render_active and err>p.max_alignment_error_samples:return reject("alignment_outside_policy")
    return dict(quality="good",reason="trusted_quality_policy")
