"""Metadata-only intake of restricted/large next-stage sources.
No raw audio, checkpoints, remote code execution, test training or mirroring.
"""
import json,collections
from huggingface_hub import HfApi
from v7_source_intake import license_of
SOURCES=[
 ('model','ASLP-lab/Easy-Turn','7d1f8b06776b575ac22e2fd4aa7913da2f4b8b98','CHECKPOINT_REVIEW'),
 ('dataset','ASLP-lab/Easy-Turn-Trainset','9d853306751aa98ef3dd7dc80dc7258f2d7c7a73','COMPONENT_RIGHTS_REVIEW'),
 ('dataset','ASLP-lab/Easy-Turn-Testset','5812651dbab429b9a4fab293de7127bfb9a56650','TEST_ONLY_COMPONENT_RIGHTS_REVIEW'),
 ('dataset','grammarly/coedit',None,'UPSTREAM_GEC_COMPONENT_RIGHTS_REVIEW'),
 ('model','kotoshu/grammar-en-cc',None,'UPSTREAM_TRAINING_AND_ONNX_SCHEMA_REVIEW'),
 ('model','proofbird/gector-bert-en',None,'UPSTREAM_TRAINING_AND_ONNX_SCHEMA_REVIEW'),
 ('dataset','google/fleurs',None,'TEST_ONLY_MANUAL_VAD_ALIGNMENT_REQUIRED'),
 ('model','FireRedTeam/FireRedVAD','b84d013776b598d52519b13d834061800d285f25','MODEL_LICENSE_AND_LABEL_ACCESS_REVIEW'),
 ('dataset','martinsr/c4_200m',None,'UNDERLYING_C4_TEXT_RIGHTS_REVIEW'),
]
def run():
    api=HfApi(token=False)
    for kind,repo,rev,hold in SOURCES:
        try:
            m=(api.model_info if kind=='model' else api.dataset_info)(repo,revision=rev,files_metadata=True)
            files=m.siblings or []
            fmt=collections.Counter(str(s.rfilename).rsplit('.',1)[-1] for s in files)
            large=[s for s in files if isinstance(s.size,int) and s.size>512*1024**2]
            print(json.dumps(dict(event='source_preflight',repo=repo,kind=kind,revision=m.sha,declared_license=license_of(m),private=bool(m.private),gated=bool(m.gated),files=len(files),known_bytes=sum(s.size for s in files if isinstance(s.size,int)),formats=dict(fmt),large_assets=len(large),lfs_verified_metadata=sum(bool(s.lfs and s.lfs.sha256) for s in files),status=hold,downloaded=False,release_eligible=False)),flush=True)
        except Exception as e:
            print(json.dumps(dict(event='source_preflight',repo=repo,status='BLOCKED_METADATA',error_type=type(e).__name__,downloaded=False)),flush=True)
if __name__=='__main__':run()
