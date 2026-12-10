package com.wordquest.speechlab.research;
import android.content.Context;
import ai.onnxruntime.*;
import org.json.*;
import java.io.*;
import java.nio.FloatBuffer;
import java.util.*;
final class QualityEngine {
 final Context ctx;QualityEngine(Context c){ctx=c;}
 static final int W=144160;
 static final double[][] COEF={{-.08397278,1.22083953,.0052439},{-.13166888,1.60915514,-.39604546},{-.06766283,1.11546468,.04602535}};
 static double poly(int i,float v){double[] p=COEF[i];return (p[0]*v+p[1])*v+p[2];}
 JSONObject analyze(short[] pcm)throws Exception{
  long start=android.os.SystemClock.elapsedRealtime();
  JSONObject m;try(InputStream in=ctx.getAssets().open("dnsmos/manifest.json")){ByteArrayOutputStream b=new ByteArrayOutputStream();byte[] x=new byte[4096];int n;while((n=in.read(x))!=-1){if(b.size()+n>100000)throw new IOException("manifest size");b.write(x,0,n);}m=new JSONObject(b.toString("UTF-8"));}
  File dir=new File(ctx.getFilesDir(),"dnsmos");if(!dir.isDirectory()&&!dir.mkdirs())throw new IOException("directory");
  File f=new File(dir,"model.onnx");if(!f.isFile()||f.length()!=m.getLong("bytes")||!PhoneEngine.hash(f).equals(m.getString("sha256"))){File tmp=new File(dir,"tmp");PhoneEngine.copy(ctx.getAssets().open("dnsmos/model.onnx"),tmp,2L*1024*1024);if(!PhoneEngine.hash(tmp).equals(m.getString("sha256")))throw new IOException("DNSMOS SHA256");if(f.exists()&&!f.delete())throw new IOException("old model");if(!tmp.renameTo(f))throw new IOException("install");}
  if(pcm.length<1600||pcm.length>160000)throw new IllegalArgumentException("PCM length");
  int repeats=(W+pcm.length-1)/pcm.length,total=repeats*pcm.length,count=0;double[] sum=new double[3],rawSum=new double[3];
  OrtEnvironment env=OrtEnvironment.getEnvironment();try(OrtSession.SessionOptions opts=new OrtSession.SessionOptions()){
   opts.setIntraOpNumThreads(1);opts.setInterOpNumThreads(1);
   try(OrtSession s=env.createSession(f.getAbsolutePath(),opts)){
    String input=m.getString("input");if(!s.getInputNames().equals(Collections.singleton(input)))throw new IOException("DNSMOS input");
    for(int pos=0;pos+W<=total;pos+=16000){float[] x=new float[W];for(int j=0;j<W;j++)x[j]=pcm[(pos+j)%pcm.length]/32768f;
     try(OnnxTensor t=OnnxTensor.createTensor(env,FloatBuffer.wrap(x),new long[]{1,W});OrtSession.Result r=s.run(Collections.singletonMap(input,t))){
      Object o=r.get(0).getValue();float[] y;if(o instanceof float[][]&&((float[][])o).length==1)y=((float[][])o)[0];else if(o instanceof float[])y=(float[])o;else throw new IOException("DNSMOS output");
      if(y.length!=3)throw new IOException("DNSMOS channels");for(int k=0;k<3;k++){if(!Float.isFinite(y[k]))throw new IOException("DNSMOS nonfinite");rawSum[k]+=y[k];sum[k]+=poly(k,y[k]);}count++;
     }
    }
   }
  }
  if(count==0)throw new IOException("DNSMOS no window");
  return new JSONObject().put("source",m.getString("source")).put("revision",m.getString("revision")).put("sha256",m.getString("sha256")).put("signal_mos",sum[0]/count).put("background_mos",sum[1]/count).put("overall_mos",sum[2]/count).put("raw",new JSONArray(Arrays.asList(rawSum[0]/count,rawSum[1]/count,rawSum[2]/count))).put("windows",count).put("repeated_short_audio",repeats>1).put("elapsed_ms",android.os.SystemClock.elapsedRealtime()-start).put("scope","Team2 V7 DNSMOS research estimator; not human MOS, pronunciation score or calibrated ASR risk").put("release_approved",false);
 }
}
