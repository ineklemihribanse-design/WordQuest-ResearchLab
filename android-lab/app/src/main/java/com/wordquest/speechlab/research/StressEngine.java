package com.wordquest.speechlab.research;
import android.content.Context;
import org.json.*;
import java.io.*;
import java.security.MessageDigest;
final class StressEngine {
 final Context ctx;StressEngine(Context c){ctx=c;}
 JSONObject analyze(short[] pcm)throws Exception{
  long t=android.os.SystemClock.elapsedRealtime();ByteArrayOutputStream b=new ByteArrayOutputStream();
  try(InputStream in=ctx.getAssets().open("stress-mobile/model.json")){byte[] buf=new byte[4096];int n;while((n=in.read(buf))!=-1){if(b.size()+n>1000000)throw new IOException("model size");b.write(buf,0,n);}}
  byte[] bytes=b.toByteArray();JSONObject m=new JSONObject(new String(bytes,java.nio.charset.StandardCharsets.UTF_8));if(!m.getString("kind").equals("two_syllable_mobile_logistic_v1")||m.getInt("sample_rate")!=16000||m.getInt("feature_dim")!=StressFeatures.DIM)throw new IOException("model contract");
  JSONArray a=m.getJSONArray("weights");if(a.length()!=StressFeatures.DIM)throw new IOException("weights");double[] w=new double[a.length()];for(int i=0;i<w.length;i++)w[i]=a.getDouble(i);
  double[] f=StressFeatures.extract(pcm);double p=StressFeatures.probability(f,w,m.getDouble("bias"));
  StringBuilder hash=new StringBuilder();for(byte v:MessageDigest.getInstance("SHA-256").digest(bytes))hash.append(String.format(java.util.Locale.US,"%02x",v&255));
  return new JSONObject().put("model",m.getString("kind")).put("model_sha256",hash.toString()).put("dataset_revision",m.getString("dataset_revision")).put("probability_second_syllable_uncalibrated",p).put("candidate",p>=.7?"second":p<=.3?"first":"uncertain").put("evaluation",m.getJSONObject("evaluation")).put("elapsed_ms",android.os.SystemClock.elapsedRealtime()-t).put("scope","isolated two-syllable lexical stress research, manually selected boundaries, no learner error diagnosis").put("release_approved",false);
 }
}
