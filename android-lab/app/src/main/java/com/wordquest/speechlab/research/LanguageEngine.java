package com.wordquest.speechlab.research;
import android.content.Context;
import org.json.*;
import java.io.*;
import java.nio.*;
import java.util.*;
import java.security.MessageDigest;
final class LanguageEngine {
 final Context ctx; LanguageEngine(Context c){ctx=c;}
 JSONObject manifest; float[][] intentW,grammarW;float[] intentB,grammarB;
 byte[] read(String name,int cap)throws IOException {try(InputStream in=ctx.getAssets().open("language-mobile/"+name)){ByteArrayOutputStream b=new ByteArrayOutputStream();byte[] a=new byte[8192];int n;while((n=in.read(a))!=-1){if(b.size()+n>cap)throw new IOException("language asset cap");b.write(a,0,n);}return b.toByteArray();}}
 String sha(byte[] a)throws Exception{StringBuilder s=new StringBuilder();for(byte x:MessageDigest.getInstance("SHA-256").digest(a))s.append(String.format(Locale.US,"%02x",x&255));return s.toString();}
 void load()throws Exception {
  if(manifest!=null)return;JSONObject m=new JSONObject(new String(read("manifest.json",1000000),java.nio.charset.StandardCharsets.UTF_8));
  if(m.getInt("dim")!=LanguageCore.DIM||!m.getString("frontend").equals("utf8-fnv1a-2to5-logcount-l2-v1"))throw new IOException("language frontend");
  int n=m.getJSONArray("intent_classes").length(),g=m.getJSONArray("grammar_classes").length();if(n!=60||g!=6)throw new IOException("class count");
  byte[] b=read("weights.f32",4*(n+g)*(LanguageCore.DIM+1));if(b.length!=4*(n+g)*(LanguageCore.DIM+1)||!sha(b).equals(m.getString("weights_sha256")))throw new IOException("language weight hash");
  FloatBuffer f=ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();float[][] iw=new float[n][LanguageCore.DIM],gw=new float[g][LanguageCore.DIM];float[] ib=new float[n],gb=new float[g];
  for(int k=0;k<n;k++){ib[k]=f.get();f.get(iw[k]);}for(int k=0;k<g;k++){gb[k]=f.get();f.get(gw[k]);}intentW=iw;intentB=ib;grammarW=gw;grammarB=gb;manifest=m;
 }
 JSONObject analyze(String text,boolean fromAudio)throws Exception{
  long start=android.os.SystemClock.elapsedRealtime();load();float[] x=LanguageCore.vector(text);double[] ip=LanguageCore.scores(x,intentW,intentB,true),gp=LanguageCore.scores(x,grammarW,grammarB,false);
  Integer[] ix=new Integer[ip.length];for(int i=0;i<ix.length;i++)ix[i]=i;Arrays.sort(ix,(a,b)->Double.compare(ip[b],ip[a]));JSONArray top=new JSONArray(),ic=manifest.getJSONArray("intent_classes");for(int i=0;i<3;i++)top.put(new JSONObject().put("intent",ic.getString(ix[i])).put("uncalibrated_score",ip[ix[i]]));
  JSONArray gr=new JSONArray(),gc=manifest.getJSONArray("grammar_classes"),ev=manifest.getJSONArray("grammar_evaluation");for(int i=0;i<gp.length;i++){JSONObject e=ev.getJSONObject(i);boolean candidate=e.getBoolean("synthetic_gate_pass")&&gp[i]>=e.getDouble("threshold");gr.put(new JSONObject().put("kind",gc.getString(i)).put("uncalibrated_score",gp[i]).put("synthetic_threshold_candidate",candidate).put("synthetic_gate_pass",e.getBoolean("synthetic_gate_pass")).put("action","abstain"));}
  return new JSONObject().put("text",text).put("input_origin",fromAudio?"Moonshine ASR (may contain recognition errors)":"manual text").put("intent_top3",top).put("intent_scope","MASSIVE general assistant intents; no Lena-domain routing").put("grammar_english_only_raw",gr).put("grammar_scope","synthetic English errors only; no language detection, no correction, no learner diagnosis; ignore scores for non-English input").put("action","abstain").put("evaluation",manifest.getJSONObject("intent_evaluation")).put("weights_sha256",manifest.getString("weights_sha256")).put("elapsed_ms",android.os.SystemClock.elapsedRealtime()-start).put("release_approved",false);
 }
}
