package com.wordquest.speechlab.research;
import android.content.Context;
import com.k2fsa.sherpa.onnx.*;
import java.io.*;
import java.util.*;
import org.json.*;
/** Exact previously benchmarked FP32 Kokoro checkpoint, with explicit voice and accent. */
final class LenaVoiceEngine {
 final Context ctx;
 private OfflineTts tts;
 private boolean lastUs;
 private File root;
 private JSONObject manifest;
 private String cacheKey="";
 private short[] cache;
 LenaVoiceEngine(Context c){ctx=c;}
 static final class Output {final short[] pcm;final JSONObject report;Output(short[] p,JSONObject r){pcm=p;report=r;}}
 void prepare()throws Exception {
  if(root!=null)return;
  JSONObject m;try(InputStream in=ctx.getAssets().open("lena/manifest.json")){ByteArrayOutputStream b=new ByteArrayOutputStream();byte[] buf=new byte[8192];int n;while((n=in.read(buf))!=-1){if(b.size()+n>2000000)throw new IOException("Lena manifest too large");b.write(buf,0,n);}m=new JSONObject(b.toString("UTF-8"));}
  File dir=new File(ctx.getFilesDir(),"lena-fp32");if(!dir.isDirectory()&&!dir.mkdirs())throw new IOException("Lena directory");
  JSONObject files=m.getJSONObject("files");Iterator<String> keys=files.keys();long total=0;
  while(keys.hasNext()){String name=keys.next();if(name.startsWith("/")||name.contains("..")||name.contains("\\"))throw new IOException("Lena asset path");JSONObject meta=files.getJSONObject(name);long size=meta.getLong("bytes");if(size<0||size>400L*1024*1024||(total+=size)>500L*1024*1024)throw new IOException("Lena asset size");File f=new File(dir,name);File parent=f.getParentFile();if(!parent.isDirectory()&&!parent.mkdirs())throw new IOException("asset directory");String hash=meta.getString("sha256");if(!f.isFile()||f.length()!=size||!PhoneEngine.hash(f).equals(hash)){File tmp=new File(parent,f.getName()+".tmp");PhoneEngine.copy(ctx.getAssets().open("lena/"+name),tmp,Math.max(1,size));if(tmp.length()!=size||!PhoneEngine.hash(tmp).equals(hash)){tmp.delete();throw new IOException("Lena SHA256: "+name);}if(f.exists()&&!f.delete())throw new IOException("old asset");if(!tmp.renameTo(f))throw new IOException("asset rename");}}
  manifest=m;root=dir;
 }
 String path(String n){return new File(root,n).getAbsolutePath();}
 Output generate(String text,boolean us,float speed)throws Exception {
  if(text.trim().isEmpty()||text.length()>300||!Float.isFinite(speed)||speed<.85f||speed>1.15f)throw new IllegalArgumentException("Lena input");
  long start=android.os.SystemClock.elapsedRealtime();prepare();String key=(us?"US":"UK")+"|"+speed+"|"+text;boolean cached=key.equals(cacheKey)&&cache!=null;long load=0;short[] pcm;
  if(cached){pcm=cache.clone();}else{
   if(tts==null||lastUs!=us){close();long a=android.os.SystemClock.elapsedRealtime();
    OfflineTtsKokoroModelConfig k=new OfflineTtsKokoroModelConfig();k.setModel(path("model.onnx"));k.setVoices(path("voices.bin"));k.setTokens(path("tokens.txt"));k.setDataDir(path("espeak-ng-data"));k.setLexicon(path(us?"lexicon-us-en.txt":"lexicon-gb-en.txt"));
    OfflineTtsModelConfig model=new OfflineTtsModelConfig();model.setKokoro(k);model.setNumThreads(2);model.setProvider("cpu");
    OfflineTtsConfig config=new OfflineTtsConfig();config.setModel(model);config.setMaxNumSentences(1);
    tts=new OfflineTts(null,config);lastUs=us;load=android.os.SystemClock.elapsedRealtime()-a;
   }
   int sid=us?6:21;if(tts.sampleRate()!=24000||tts.numSpeakers()<=sid)throw new IOException("Lena model contract");
   GeneratedAudio audio=tts.generate(text,sid,speed);float[] x=audio.getSamples();if(audio.getSampleRate()!=24000||x.length<100||x.length>24000*180)throw new IOException("Lena audio length/rate");
   pcm=new short[x.length];double energy=0;for(int i=0;i<x.length;i++){if(!Float.isFinite(x[i]))throw new IOException("Lena nonfinite");energy+=x[i]*x[i];pcm[i]=(short)Math.round(Math.max(-1,Math.min(1,x[i]))*32767);}
   if(energy/x.length<1e-10)throw new IOException("Lena silent");if(pcm.length<=24000*30){cache=pcm.clone();cacheKey=key;}else{cache=null;cacheKey="";}
  }
  long elapsed=android.os.SystemClock.elapsedRealtime()-start;
  JSONObject r=new JSONObject().put("engine","Kokoro FP32 / Sherpa ONNX").put("source",manifest.getString("source")).put("revision",manifest.getString("revision")).put("sha256",manifest.getJSONObject("files").getJSONObject("model.onnx").getString("sha256")).put("voice",us?"Nicole":"Emma").put("accent",us?"US":"UK").put("speed",speed).put("sample_rate",24000).put("samples",pcm.length).put("duration_s",pcm.length/24000.).put("load_ms",load).put("elapsed_ms",elapsed).put("cache_hit",cached).put("scope","research voice synthesis; device listening quality not validated").put("release_approved",false);
  return new Output(pcm,r);
 }
 void close(){if(tts!=null){tts.release();tts=null;}cache=null;cacheKey="";}
}
