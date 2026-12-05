"""Offline Turkish-L1 test runner. Real recordings never leave local storage.
No training, no network downloads, no threshold selection, no release approval.
Run with a local base model at the pinned revision and verified local checkpoints.
"""
import argparse
import collections
import hashlib
import json
import pathlib
import re
import unittest

from validate_private_phoneme_manifest import validate, evaluate_predictions, need

BASE_REV = "bef918530717a49a4c5cf20bc4e364e885cb6a5b"
TURKISH = {"turkish", "türkçe", "turkce"}
# Preserve distinct unsupported sounds: never silently fold /ʌ/, /ɔ/, /ʒ/.
ALIASES = {"ɡ":"g", "ɹ":"r", "ʧ":"tʃ", "ʤ":"dʒ", "iː":"i", "uː":"u"}
def normalize(p):
    return ALIASES.get(p,p)

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def prepare(rows,training_hashes):
    # Validate() checks leakage within the supplied manifest. External training
    # hash inventory must be independently verified by the corpus custodian.
    cohort=[]
    for r in rows:
        if r["split"]!="test" or r["self_reported_l1"].strip().casefold() not in TURKISH:continue
        if r["quality_status"]!="usable" or r["adjudication_status"] not in ("agreed","adjudicated"):continue
        need(r["sha256"] not in training_hashes,"training recording overlap")
        copy=dict(r)
        for field in ("reference_phones","actual_phone_sequence"):
            copy[field]=[normalize(p) for p in r[field]]
        cohort.append(copy)
    need(bool(cohort),"no eligible Turkish test recordings")
    return cohort

def collapse(path,vocab,blank):
    out=[];last=None
    for token in path:
        if token!=last and token!=blank:
            # Unsupported output channels cannot silently disappear.
            out.append(vocab.get(token,"[unsupported]"))
        last=token
    return out

def decode(model,extractor,audio,rate,vocab):
    import numpy as np
    import torch
    from scipy.signal import resample_poly
    import math
    if not np.isfinite(audio).all() or audio.std()<1e-5:return None
    if rate!=16000:
        g=math.gcd(rate,16000)
        audio=resample_poly(audio,16000//g,rate//g).astype("float32")
    with torch.no_grad():
        z=extractor(audio,sampling_rate=16000,return_tensors="pt").input_values
        logits=model(z).logits
        if not torch.isfinite(logits).all():return None
        return collapse(logits[0].argmax(-1).tolist(),vocab,41)

def run(args):
    import os
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    import torch
    import soundfile as sf
    from transformers import Wav2Vec2ForCTC,Wav2Vec2FeatureExtractor
    from safetensors.torch import load_file
    torch.set_num_threads(4)
    rows=[json.loads(l) for l in args.manifest.read_text(encoding="utf8").splitlines() if l.strip()]
    intake=validate(rows,args.audio_root)
    training=json.loads(args.training_hashes.read_text())
    need(isinstance(training,list) and all(isinstance(h,str) and re.fullmatch(r"[0-9a-f]{64}",h) for h in training),"invalid training hash inventory")
    cohort=prepare(rows,set(training))
    # Require pinned base snapshot path and hash-pinned comparison checkpoints.
    need(args.base_dir.resolve().name==BASE_REV,"base snapshot directory must match pinned revision")
    mapping=json.loads((args.base_dir/"vocab.json").read_text())
    need(mapping.get("[PAD]")==41 and set(mapping.values())==set(range(42)),"unexpected vocabulary")
    vocab={v:normalize(k) for k,v in mapping.items() if k not in ("[PAD]","[UNK]","|"," ")}
    supported=set(vocab.values())
    unsupported=sum(any(p not in supported for p in r["reference_phones"]+r["actual_phone_sequence"]) for r in cohort)
    model=Wav2Vec2ForCTC.from_pretrained(str(args.base_dir),local_files_only=True,use_safetensors=False)
    extractor=Wav2Vec2FeatureExtractor.from_pretrained(str(args.base_dir),local_files_only=True)
    need(model.config.vocab_size==44 and model.config.pad_token_id==41,"unexpected model contract")
    model.eval()
    expected={n for n,_ in model.named_parameters() if n.startswith("lm_head.") or any(n.startswith("wav2vec2.encoder.layers."+str(i)+".") for i in range(len(model.wav2vec2.encoder.layers)-4,len(model.wav2vec2.encoder.layers)))}
    report=dict(test_only=True,aggregate_only=True,release_approved=False,base_revision=BASE_REV,records=len(cohort),speakers=len({r["speaker_id"] for r in cohort}),unsupported_reference_or_actual_records=unsupported,checkpoints={})
    for name,checkpoint,sha in args.checkpoint:
        need(re.fullmatch(r"[A-Za-z0-9_-]{1,40}",name) and name not in report["checkpoints"],"invalid comparison name")
        cp=pathlib.Path(checkpoint)
        need(re.fullmatch(r"[0-9a-f]{64}",sha) and digest(cp)==sha,"checkpoint hash mismatch")
        weights=load_file(str(cp))
        need(set(weights)==expected,"checkpoint contract mismatch")
        state=model.load_state_dict(weights,strict=False)
        need(not state.unexpected_keys and not(set(state.missing_keys)&expected),"checkpoint load mismatch")
        predictions=[]
        for r in cohort:
            # Read only eligible test audio; no optimizer is constructed.
            audio,rate=sf.read(str(args.audio_root/r["audio_path"]),dtype="float32")
            seq=decode(model,extractor,audio,rate,vocab)
            predictions.append(dict(sha256=r["sha256"],status="decoded" if seq is not None else "abstain",predicted_phones=seq))
        report["checkpoints"][name]=dict(sha256=sha,metrics=evaluate_predictions(cohort,predictions)["scopes"]["turkish"])
    report["limitation"]="Greedy decoded sequence benchmark, not calibrated Lena UI claims. Unsupported sounds are counted, not folded. Hash inventory detects identical audio only; independent speakers, source permission and annotation provenance must be verified externally. No training or tuning."
    args.report.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")

class Tests(unittest.TestCase):
    def test_ctc_repeats(self):
        self.assertEqual(collapse([3,3,41,3,42],{3:"æ"},41),["æ","æ","[unsupported]"])
    def test_no_fold(self):
        self.assertEqual(normalize("ʌ"),"ʌ")
        self.assertEqual(normalize("ɔ"),"ɔ")
        self.assertEqual(normalize("ʒ"),"ʒ")
    def test_test_only(self):
        row=dict(split="test",self_reported_l1="Turkish",quality_status="usable",adjudication_status="agreed",sha256="abc",reference_phones=["ɹ","iː"],actual_phone_sequence=["r","i"])
        self.assertEqual(len(prepare([row,dict(row,split="train"),dict(row,self_reported_l1="English")],set())),1)
        self.assertEqual(prepare([row],set())[0]["reference_phones"],["r","i"])
    def test_leak(self):
        row=dict(split="test",self_reported_l1="Turkish",quality_status="usable",adjudication_status="agreed",sha256="abc",reference_phones=["i"],actual_phone_sequence=["i"])
        with self.assertRaises(ValueError):prepare([row],{"abc"})
    def test_empty(self):
        with self.assertRaises(ValueError):prepare([],set())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    for name in ("manifest","audio-root","base-dir","training-hashes","report"):p.add_argument("--"+name,type=pathlib.Path)
    p.add_argument("--checkpoint",nargs=3,action="append",metavar=("NAME","LOCAL_PATH","SHA256"))
    a=p.parse_args()
    if a.self_test:
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
        raise SystemExit(0 if result.wasSuccessful() else 1)
    if not all((a.manifest,a.audio_root,a.base_dir,a.training_hashes,a.report,a.checkpoint)):p.error("all offline input arguments required")
    try:run(a)
    except Exception:raise SystemExit("Benchmark rejected: check local data permissions, model hashes, dependencies and schema. No private data logged.")
if __name__=="__main__":main()
