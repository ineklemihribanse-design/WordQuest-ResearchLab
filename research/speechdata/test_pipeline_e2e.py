"""V0.7 end-to-end regression: real ONNX Runtime, synthetic WAV and
constant-output synthetic models only. No claim of speech accuracy."""
import json, pathlib, tempfile, unittest, wave
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from source_registry import Tests as RegistryFixtures
from segment_audio import segment, digest
from propose_phones import load_specs, propose
from annotation_queue import build_queue, accept_labels
from export_manifest import assign, assemble
from partition_origins import partition

def fixture_model(path, token):
    logits=np.eye(3,dtype=np.float32)[[token,token,0]][None,:,:]
    graph=helper.make_graph(
        [helper.make_node("Constant",[],["logits"],value=numpy_helper.from_array(logits))],
        "synthetic_fixture",
        [helper.make_tensor_value_info("input_values",TensorProto.FLOAT,[1,"samples"])],
        [helper.make_tensor_value_info("logits",TensorProto.FLOAT,[1,3,3])])
    model=helper.make_model(graph,opset_imports=[helper.make_opsetid("",13)],ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model,str(path))
    return dict(model_id=path.stem,model_family=path.stem,file=path.name,sha256=digest(path),
        labels=[None,"θ","t"],blank=0,excluded=[],output_name="logits")

class TestPipeline(unittest.TestCase):
    def test_full(self):
        with tempfile.TemporaryDirectory() as d:
            root=pathlib.Path(d);src=root/"source";src.mkdir()
            md=root/"models";md.mkdir();out=root/"segments"
            file=src/"fixture.wav"
            t=np.arange(16000)/16000
            pcm=(4000*np.sin(2*np.pi*200*t)).astype("<i2")
            with wave.open(str(file),"wb") as f:
                f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000);f.writeframes(pcm.tobytes())
            source=dict(RegistryFixtures().approved(),asset_sha256=digest(file),
                        use_scope="personal_research_only",commercial_training_permission=False)
            request=dict(segment_id="clip",source_id=source["source_id"],source_wav=file.name,start_ms=0,end_ms=500,
                reviewed_single_speaker=True,reviewed_english=True,reference_text="Synthetic fixture")
            self.assertEqual(segment([source],[request],src,out)["reviewable"],1)
            segments=[json.loads(s) for s in (out/"private_segments.jsonl").read_text().splitlines()]
            references=[dict(segment_id="clip",segment_sha256=segments[0]["sha256"],reference_phones=["θ"])]
            specs=[fixture_model(md/"model_a.onnx",1),fixture_model(md/"model_b.onnx",2)]
            models=load_specs(specs,md)
            proposals=propose(segments,references,models,out)
            queue=build_queue(segments,proposals)
            self.assertEqual(queue[0]["review_priority"],"model_disagreement")
            self.assertFalse(queue[0]["verified"])
            self.assertEqual(accept_labels(queue,[]),[])
            review=dict(segment_id="clip",segment_sha256=segments[0]["sha256"],
                annotator_1="fixture_r1",annotator_2="fixture_r2",independent_blind_transcriptions=True,
                phones_1=["t"],phones_2=["t"],acceptable_variant=False,quality_status="usable")
            labels=accept_labels(queue,[review])
            salt=b"synthetic fixture salt only!"*2
            assignments=[dict(speaker_id=source["speaker_id"],split=assign(source["speaker_id"],salt))]
            rows,report=assemble([source],segments,labels,assignments,salt,out)
            self.assertEqual(len(rows),1)
            self.assertTrue(report["intake"]["personal_research_only"])
            self.assertFalse(report["release_approved"])
            origin=[dict(sha256=rows[0]["sha256"],origin="synthetic",reviewer_id="fixture",evidence_id="fixture",reviewed=True)]
            natural,auxiliary,report=partition(rows,origin)
            self.assertFalse(natural or auxiliary)
            self.assertEqual(report["excluded"]["synthetic_or_unknown"],1)
            with self.assertRaises(ValueError):
                load_specs([specs[0],dict(specs[1],sha256="0"*64)],md)
            with self.assertRaises(ValueError):
                propose(segments,[dict(references[0],segment_sha256="0"*64)],models,out)
            with self.assertRaises(ValueError):
                assemble([source],segments,queue,assignments,salt,out)
            print("SPEECHDATA_E2E_OK: synthetic ONNX inference, review, export, synthetic exclusion")

if __name__=="__main__":unittest.main(verbosity=2)
