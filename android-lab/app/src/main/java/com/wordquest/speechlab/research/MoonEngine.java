package com.wordquest.speechlab.research;
import android.content.Context;
import com.k2fsa.sherpa.onnx.*;
import java.io.*;
import java.util.*;
import org.json.*;
final class MoonEngine {
 final Context ctx;MoonEngine(Context c){ctx=c;}
 final String[] names={"preprocess.onnx","encode.int8.onnx","uncached_decode.int8.onnx","cached_decode.int8.onnx","tokens.txt"};
 JSONObject manifest;File root;OfflineRecognizer recognizer;
 void prepare()throws Exception{
  if(root!=null)return;ByteArrayOutputStream b=new ByteArrayOutputStream();try(InputStream in=ctx.getAssets().open("moonshine/manifest.json")){byte[] x=new byte[4096];int n;while((n=in.read(x))!=-1){if(b.size()+n>100000)throw new IOException("manifest size");b.write(x,0,n);}}
  JSONObject m=new JSONObject(b.toString("UTF-8"));File d=new File(ctx.getFilesDir(),"moonshine");if(!d.isDirectory()&&!d.mkdirs())throw new IOException("model dir");
  long total=0;for(String name:names){JSONObject meta=m.getJSONObject("files").getJSONObject(name);long size=meta.getLong("bytes");if(size<=0||size>100*1024*1024||(total+=size)>150*1024*1024)throw new IOException("model size");File f=new File(d,name);if(!f.isFile()||f.length()!=size||!PhoneEngine.hash(f).equals(meta.getString("sha256"))){File tmp=new File(d,name+".tmp");PhoneEngine.copy(ctx.getAssets().open("moonshine/"+name),tmp,size);if(tmp.length()!=size||!PhoneEngine.hash(tmp).equals(meta.getString("sha256")))throw new IOException("model hash");if(f.exists()&&!f.delete())throw new IOException("old model");if(!tmp.renameTo(f))throw new IOException("model rename");}}
  root=d;manifest=m;
 }
 String path(String n){return new File(root,n).getAbsolutePath();}
 JSONObject analyze(short[] pcm,String prompt)throws Exception{
  long t=android.os.SystemClock.elapsedRealtime();prepare();if(pcm.length<1600||pcm.length>160000)throw new IOException("PCM length");long load=0;
  if(recognizer==null){long s=android.os.SystemClock.elapsedRealtime();OfflineMoonshineModelConfig k=new OfflineMoonshineModelConfig();k.setPreprocessor(path(names[0]));k.setEncoder(path(names[1]));k.setUncachedDecoder(path(names[2]));k.setCachedDecoder(path(names[3]));OfflineModelConfig m=new OfflineModelConfig();m.setMoonshine(k);m.setTokens(path(names[4]));m.setNumThreads(2);m.setProvider("cpu");m.setModelType("moonshine");OfflineRecognizerConfig cfg=new OfflineRecognizerConfig();cfg.setModelConfig(m);cfg.setDecodingMethod("greedy_search");recognizer=new OfflineRecognizer(null,cfg);load=android.os.SystemClock.elapsedRealtime()-s;}
  float[] x=new float[pcm.length];for(int i=0;i<x.length;i++)x[i]=pcm[i]/32768f;OfflineStream stream=recognizer.createStream();String text;long decode=android.os.SystemClock.elapsedRealtime();try{stream.acceptWaveform(x,16000);recognizer.decode(stream);text=recognizer.getResult(stream).getText();}finally{stream.release();}
  if(text==null)throw new IOException("null transcript");String[] ref=words(prompt),hyp=words(text);int edits=distance(ref,hyp);
  return new JSONObject().put("source",manifest.getString("source")).put("revision",manifest.getString("revision")).put("transcript",text).put("same_audio_as_phoneme_analysis",true).put("prompt",prompt).put("prompt_word_edits",ref.length==0?JSONObject.NULL:edits).put("prompt_deviation",ref.length==0?JSONObject.NULL:(double)edits/ref.length).put("elapsed_ms",android.os.SystemClock.elapsedRealtime()-t).put("decode_ms",android.os.SystemClock.elapsedRealtime()-decode).put("load_ms",load).put("scope","V7 offline ASR on exact same PCM; prompt deviation is not verbatim WER or grammar diagnosis").put("release_approved",false);
 }
 static String[] words(String s){String q=s.toLowerCase(Locale.ROOT).replaceAll("[^\\p{L}\\p{N}']+"," ").trim();return q.isEmpty()?new String[0]:q.split(" +");}
 static int distance(String[] a,String[] b){int[] d=new int[b.length+1];for(int j=0;j<=b.length;j++)d[j]=j;for(int i=1;i<=a.length;i++){int prev=d[0];d[0]=i;for(int j=1;j<=b.length;j++){int old=d[j];d[j]=Math.min(Math.min(d[j]+1,d[j-1]+1),prev+(a[i-1].equals(b[j-1])?0:1));prev=old;}}return d[b.length];}
 void close(){if(recognizer!=null){recognizer.release();recognizer=null;}}
}
