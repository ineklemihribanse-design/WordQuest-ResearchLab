package com.wordquest.speechlab.research;
import android.content.Context;
import ai.onnxruntime.*;
import java.io.*;
import java.nio.*;
import java.util.*;
import org.json.*;
final class VadEngine {
 final Context ctx; VadEngine(Context c){ctx=c;}
 JSONObject analyze(short[] pcm)throws Exception{
  if(pcm.length<512||pcm.length>160000)throw new IOException("VAD PCM length");
  long start=android.os.SystemClock.elapsedRealtime();JSONObject m;
  try(InputStream in=ctx.getAssets().open("silero/manifest.json")){ByteArrayOutputStream b=new ByteArrayOutputStream();byte[] z=new byte[4096];int n;while((n=in.read(z))!=-1){if(b.size()+n>100000)throw new IOException("manifest");b.write(z,0,n);}m=new JSONObject(b.toString("UTF-8"));}
  File d=new File(ctx.getFilesDir(),"silero");if(!d.isDirectory()&&!d.mkdirs())throw new IOException("directory");
  File f=new File(d,"model.onnx");if(!f.isFile()||f.length()!=m.getLong("bytes")||!PhoneEngine.hash(f).equals(m.getString("sha256"))){File temp=new File(d,"model.tmp");PhoneEngine.copy(ctx.getAssets().open("silero/model.onnx"),temp,4*1024*1024);if(temp.length()!=m.getLong("bytes")||!PhoneEngine.hash(temp).equals(m.getString("sha256")))throw new IOException("Silero hash");if(f.exists()&&!f.delete())throw new IOException("old model");if(!temp.renameTo(f))throw new IOException("install");}
  OrtEnvironment env=OrtEnvironment.getEnvironment();float[] p=new float[(pcm.length+511)/512];float[] state=new float[256];VadCore.State front=new VadCore.State();
  try(OrtSession.SessionOptions opt=new OrtSession.SessionOptions()){
   opt.setIntraOpNumThreads(1);opt.setInterOpNumThreads(1);
   try(OrtSession s=env.createSession(f.getAbsolutePath(),opt);OnnxTensor rate=OnnxTensor.createTensor(env,LongBuffer.wrap(new long[]{16000}),new long[]{})){
    if(!s.getInputNames().equals(new HashSet<>(Arrays.asList("input","state","sr")))||!s.getOutputNames().equals(new HashSet<>(Arrays.asList("output","stateN"))))throw new IOException("Silero ABI");
    for(int i=0;i<p.length;i++){float[] x=front.input(pcm,i*512);
     try(OnnxTensor input=OnnxTensor.createTensor(env,FloatBuffer.wrap(x),new long[]{1,576});OnnxTensor st=OnnxTensor.createTensor(env,FloatBuffer.wrap(state),new long[]{2,1,128})){
      Map<String,OnnxTensor> map=new HashMap<>();map.put("input",input);map.put("state",st);map.put("sr",rate);
      try(OrtSession.Result r=s.run(map)){
       Object v=r.get("output").orElseThrow(()->new IOException("output")).getValue(),n=r.get("stateN").orElseThrow(()->new IOException("state")).getValue();
       if(!(v instanceof float[][])||!(n instanceof float[][][]))throw new IOException("Silero output type");
       float[][] q=(float[][])v;float[][][] ns=(float[][][])n;
       if(q.length!=1||q[0].length!=1||ns.length!=2||ns[0].length!=1||ns[1].length!=1||ns[0][0].length!=128||ns[1][0].length!=128)throw new IOException("Silero output shape");
       p[i]=q[0][0];if(!Float.isFinite(p[i])||p[i]<0||p[i]>1)throw new IOException("Silero score");
       for(int j=0;j<2;j++)for(int k=0;k<128;k++){float a=ns[j][0][k];if(!Float.isFinite(a))throw new IOException("state nonfinite");state[j*128+k]=a;}
      }
     }
    }
   }
  }
  JSONArray probs=new JSONArray(),regions=new JSONArray();int covered=0;for(float q:p)probs.put(q);
  for(int[] r:VadCore.regions(p,pcm.length)){regions.put(new JSONObject().put("start_s",r[0]/16000.).put("end_s",r[1]/16000.));covered+=r[1]-r[0];}
  return new JSONObject().put("source",m.getString("source")).put("revision",m.getString("revision")).put("sha256",m.getString("sha256")).put("window_ms",32).put("frame_probabilities",probs).put("regions",regions).put("speech_fraction",(double)covered/pcm.length).put("threshold_on",.5).put("threshold_off",.35).put("elapsed_ms",android.os.SystemClock.elapsedRealtime()-start).put("scope","recorded-window recurrent VAD, experimental hysteresis, no live microphone gating or labelled accuracy claim").put("release_approved",false);
 }
}
