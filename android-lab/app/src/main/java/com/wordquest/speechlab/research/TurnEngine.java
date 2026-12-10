package com.wordquest.speechlab.research;
import android.content.Context;
import ai.onnxruntime.*;
import java.io.*;
import java.nio.FloatBuffer;
import java.util.*;
import org.json.*;
final class TurnEngine {
 final Context ctx;TurnEngine(Context c){ctx=c;}
 JSONObject analyze(short[] pcm)throws Exception{
  long start=android.os.SystemClock.elapsedRealtime();
  JSONObject m;try(InputStream in=ctx.getAssets().open("smartturn/manifest.json")){ByteArrayOutputStream b=new ByteArrayOutputStream();byte[] buf=new byte[4096];int n;while((n=in.read(buf))!=-1){if(b.size()+n>100000)throw new IOException("manifest");b.write(buf,0,n);}m=new JSONObject(b.toString("UTF-8"));}
  File dir=new File(ctx.getFilesDir(),"smartturn");if(!dir.isDirectory()&&!dir.mkdirs())throw new IOException("directory");
  File model=new File(dir,"model.onnx");if(!model.isFile()||model.length()!=m.getLong("bytes")||!PhoneEngine.hash(model).equals(m.getString("sha256"))){File temp=new File(dir,"model.tmp");PhoneEngine.copy(ctx.getAssets().open("smartturn/model.onnx"),temp,50L*1024*1024);if(!PhoneEngine.hash(temp).equals(m.getString("sha256"))){temp.delete();throw new IOException("Smart Turn SHA256");}if(model.exists()&&!model.delete())throw new IOException("old model");if(!temp.renameTo(model))throw new IOException("model install");}
  float[] mel=TurnFeatures.readFloats(ctx.getAssets().open("smartturn/mel.f32"),TurnFeatures.K*TurnFeatures.M),z=TurnFeatures.extract(pcm,mel);
  OrtEnvironment env=OrtEnvironment.getEnvironment();try(OrtSession.SessionOptions opts=new OrtSession.SessionOptions()){
   opts.setIntraOpNumThreads(1);opts.setInterOpNumThreads(1);
   try(OrtSession s=env.createSession(model.getAbsolutePath(),opts);OnnxTensor input=OnnxTensor.createTensor(env,FloatBuffer.wrap(z),new long[]{1,80,800})){
    if(!s.getInputNames().equals(Collections.singleton("input_features")))throw new IOException("Smart Turn input");
    try(OrtSession.Result r=s.run(Collections.singletonMap("input_features",input))){
     Object o=r.get(0).getValue();float p;
     if(o instanceof float[]&&((float[])o).length==1)p=((float[])o)[0];else if(o instanceof float[][]&&((float[][])o).length==1&&((float[][])o)[0].length==1)p=((float[][])o)[0][0];else if(o instanceof Float)p=(Float)o;else throw new IOException("Smart Turn output shape");
     if(!Float.isFinite(p)||p<0||p>1)throw new IOException("Smart Turn output range");
     return new JSONObject().put("source",m.getString("source")).put("revision",m.getString("revision")).put("sha256",m.getString("sha256")).put("end_probability",p).put("threshold",.5).put("binary_end_candidate",p>.5).put("calibrated_threshold",.67).put("calibrated_end_candidate",p>=.67).put("calibration_source_run",48549511831L).put("calibration_scope","training-pool source holdout; no independent test; not approved live timing").put("calibration_dev",new JSONObject().put("records",1948).put("balanced_accuracy",.9713070383040181).put("false_complete",.03458799593082401)).put("inference_and_preprocess_ms",android.os.SystemClock.elapsedRealtime()-start).put("scope","frozen recorded-window binary endpoint research; not continuous turn or product approval").put("release_approved",false);
    }
   }
  }
 }
}
