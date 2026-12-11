"""ExecuTorch XNNPACK export/runtime smoke. Synthetic linear block, not
Olmicro weights, full LLM, Android, or release acceptance."""
import json,pathlib,tempfile,time,platform
import numpy as np
import torch
from torch import nn
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e,convert_pt2e
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import XNNPACKQuantizer,get_symmetric_quantization_config
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import to_edge_transform_and_lower
from executorch.runtime import Runtime
class Block(nn.Module):
    def __init__(self):
        super().__init__();self.a=nn.Linear(512,1024,bias=False);self.b=nn.Linear(1024,512,bias=False)
    def forward(self,x):return self.b(torch.relu(self.a(x)))+x
def run(root):
    torch.manual_seed(762);torch.set_num_threads(2)
    model=Block().eval();sample=(torch.randn(1,16,512),)
    test=[(torch.randn(1,16,512),) for _ in range(24)]
    with torch.no_grad():ref=[model(*x) for x in test]
    graph=torch.export.export(model,sample).module()
    q=XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True,is_dynamic=True))
    prepared=prepare_pt2e(graph,q)
    for _ in range(8):prepared(torch.randn(1,16,512))
    quant=convert_pt2e(prepared)
    runtime=Runtime.get()
    for name,m in [('fp32',model),('int8',quant)]:
        ep=torch.export.export(m,sample)
        edge=to_edge_transform_and_lower(ep,partitioner=[XnnpackPartitioner()])
        graph_text=str(edge.exported_program().graph_module.graph)
        assert 'executorch_call_delegate' in graph_text,'XNNPACK delegation absent'
        p=pathlib.Path(root)/(name+'.pte');p.write_bytes(edge.to_executorch().buffer)
        method=runtime.load_program(str(p)).load_method('forward')
        times=[];errors=[]
        for i,x in enumerate(test):
            t=time.perf_counter();out=method.execute(x)[0];times.append((time.perf_counter()-t)*1000)
            assert out.shape==ref[i].shape and torch.isfinite(out).all()
            errors.append(float((out-ref[i]).norm()/ref[i].norm().clamp_min(1e-9)))
        print(json.dumps(dict(experiment='edgelab_xnnpack_smoke_v1',arm=name,architecture=platform.machine(),program_bytes=p.stat().st_size,delegated=True,probes=len(test),relative_l2_max=max(errors),p95_ms=float(np.percentile(times,95)),numeric_gate=max(errors)<(.05 if name=='int8' else .0001),release_eligible=False,scope='synthetic two-linear block exported and executed in Linux ExecuTorch runtime; not whole Olmicro or Android')),flush=True)
        assert max(errors)<(.05 if name=='int8' else .0001)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as w:run(w)
