"""Actual portable trained weights: temporary package replay through the
existing JVM feature/scoring methods, Python numerical comparison, no APK."""
import argparse,base64,json,subprocess,sys,tempfile,zipfile,math
from pathlib import Path
import numpy as np
from real_mobile_pack_v1 import ROOT,sha
JAVA=ROOT/"android-lab/app/src/main/java/com/wordquest/speechlab/research"
ASSETS={"stress-mobile":"prepare_stress_mobile.py","language-mobile":"prepare_language_mobile.py"}
BRIDGE=r"""
package com.wordquest.speechlab.research;
import java.io.*;
import java.nio.*;
import java.nio.file.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
public class PortableReplay {
 public static void main(String[] args)throws Exception{
  if(args[0].equals("language")){
   ByteBuffer bb=ByteBuffer.wrap(Files.readAllBytes(Path.of(args[1]))).order(ByteOrder.LITTLE_ENDIAN);
   float[][] w=new float[66][8192];float[] b=new float[66];
   for(int j=0;j<66;j++){b[j]=bb.getFloat();for(int i=0;i<8192;i++)w[j][i]=bb.getFloat();}
   if(bb.hasRemaining())throw new AssertionError("trailing weights");
   for(String line:Files.readAllLines(Path.of(args[2]))){
    float[] x=LanguageCore.vector(new String(Base64.getDecoder().decode(line),StandardCharsets.UTF_8));
    double[] a=LanguageCore.scores(x,Arrays.copyOfRange(w,0,60),Arrays.copyOfRange(b,0,60),true);
    double[] c=LanguageCore.scores(x,Arrays.copyOfRange(w,60,66),Arrays.copyOfRange(b,60,66),false);
    for(double v:a)System.out.print(v+",");for(int i=0;i<c.length;i++)System.out.print(c[i]+(i+1==c.length?"":","));
    System.out.println();
   }
  }else{
   String[] f=Files.readString(Path.of(args[1])).trim().split(",");
   double bias=Double.parseDouble(f[0]);double[] w=new double[34];
   for(int i=0;i<34;i++)w[i]=Double.parseDouble(f[i+1]);
   for(int n:new int[]{3200,8000,16000}){
    short[] x=new short[n];for(int i=0;i<n;i++)x[i]=(short)Math.round(6000*Math.sin(2*Math.PI*(i<n/2?180:240)*i/16000.0));
    double[] v=StressFeatures.extract(x);
    for(double z:v)System.out.print(z+",");System.out.println(StressFeatures.probability(v,w,bias));
   }
  }
 }
}
"""
def inspect(root,kind):
    names={"model.json","NOTICE.txt"} if kind=="stress-mobile" else {"manifest.json","weights.f32","NOTICE.txt","LAPSUS-ATTRIBUTION.txt"}
    assert {p.name for p in root.iterdir()}==names and all(p.is_file() and not p.is_symlink() for p in root.iterdir())
    d=json.loads((root/("model.json" if kind=="stress-mobile" else "manifest.json")).read_text());assert d["release_approved"] is False
    assert (root/"NOTICE.txt").stat().st_size>0
    if kind=="stress-mobile":
        assert d["feature_dim"]==34 and len(d["weights"])==34 and np.isfinite([d["bias"]]+d["weights"]).all()
    else:
        w=root/"weights.f32";assert d["dim"]==8192 and len(d["intent_classes"])==60 and len(d["grammar_classes"])==6
        assert w.stat().st_size==4*66*8193 and sha(w)==d["weights_sha256"] and np.isfinite(np.fromfile(w,dtype="<f4")).all()
    return d
def replay(root,kind,d,work,cp):
    if kind=="stress-mobile":
        p=work/"stress.csv";p.write_text(",".join(map(str,[d["bias"]]+d["weights"])))
        raw=subprocess.check_output(["java","-cp",str(cp),"com.wordquest.speechlab.research.PortableReplay","stress",str(p)],text=True)
        a=np.array([[float(v) for v in line.split(",")] for line in raw.splitlines()]);assert a.shape==(3,35)
        expected=1/(1+np.exp(-np.clip(a[:,:34]@np.asarray(d["weights"])+d["bias"],-700,700)))
        assert np.max(abs(expected-a[:,34]))<1e-9
        return a[:,34],float(np.max(abs(expected-a[:,34])))
    # Import existing frontend without retraining; Java score uses actual weights.
    sys.path.insert(0,str(ROOT/"android-lab"))
    from prepare_language_mobile import matrix
    texts=["Hello there!","I don't know.","She goes to school.","She go to school.","Türkçe İngilizce","Can you help me?","Please repeat.",""]
    p=work/"language.txt";p.write_text("\n".join(base64.b64encode(x.encode()).decode() for x in texts)+"\n")
    raw=subprocess.check_output(["java","-cp",str(cp),"com.wordquest.speechlab.research.PortableReplay","language",str(root/"weights.f32"),str(p)],text=True)
    a=np.array([[float(v) for v in line.split(",")] for line in raw.splitlines()]);assert a.shape==(len(texts),66)
    w=np.fromfile(root/"weights.f32",dtype="<f4").reshape(66,8193).astype("float64")
    logits=matrix(texts).astype("float64")@w[:,1:].T+w[:,0]
    gold=1/(1+np.exp(-np.clip(logits,-700,700)));gold[:,:60]/=gold[:,:60].sum(1,keepdims=True)
    err=float(np.max(abs(a-gold)));assert err<1e-5
    return a,err
def run(kind):
    cp=Path("/tmp/speechlab-tests");cp.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        work=Path(t);src=work/"PortableReplay.java";src.write_text(BRIDGE)
        subprocess.run(["javac","-d",str(cp),str(JAVA/"LanguageCore.java"),str(JAVA/"StressFeatures.java"),str(ROOT/"android-lab/tests/LanguageCoreTest.java"),str(src)],check=True)
        subprocess.run([sys.executable,"-u",str(ROOT/"android-lab"/ASSETS[kind])],cwd=ROOT,check=True)
        root=ROOT/"android-lab/app/src/main/assets"/kind;d=inspect(root,kind);a,e=replay(root,kind,d,work,cp)
        dest=work/"restore";dest.mkdir();pack=work/"portable.zip"
        with zipfile.ZipFile(pack,"w",compression=zipfile.ZIP_STORED) as z:
            for p in sorted(root.iterdir()):z.write(p,p.name)
        with zipfile.ZipFile(pack) as z:
            names=z.namelist();assert len(names)==len(set(names)) and set(names)=={p.name for p in root.iterdir()}
            for n in names:
                assert z.getinfo(n).file_size==(root/n).stat().st_size
                (dest/n).write_bytes(z.read(n))
        assert {p.name:sha(p) for p in root.iterdir()}=={p.name:sha(p) for p in dest.iterdir()}
        dd=inspect(dest,kind);b,f=replay(dest,kind,dd,work,cp)
        assert np.array_equal(a,b)
        print("PORTABLE_PACK",json.dumps(dict(asset=kind,pack_bytes=pack.stat().st_size,pack_sha256=sha(pack),files=len(names),replay_cases=len(a),python_jvm_max_diff=max(e,f),pack_replay_max_diff=float(np.max(abs(a-b))),evaluation=d.get("evaluation",d.get("intent_evaluation")),grammar_evaluation=d.get("grammar_evaluation"),release_eligible=False,android_runtime_verified=False,redistribution_approved=False,apk_built=False,scope="actual trained portable weights and existing Java scoring on Linux JVM, temporary package; held research metrics, no independent learner/device acceptance"),allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--asset",choices=ASSETS,required=True);run(p.parse_args().asset)
