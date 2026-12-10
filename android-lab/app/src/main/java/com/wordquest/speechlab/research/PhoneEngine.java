package com.wordquest.speechlab.research;
import android.content.Context;
import ai.onnxruntime.*;
import org.json.*;
import java.io.*;
import java.nio.FloatBuffer;
import java.security.MessageDigest;
import java.util.*;
import java.util.zip.*;
final class PhoneEngine {
 final Context ctx; final String slot; PhoneEngine(Context c){this(c,"A");} PhoneEngine(Context c,String slot){ctx=c; if(!Arrays.asList("A","B","C").contains(slot))throw new IllegalArgumentException("slot");this.slot=slot;}
 static final long MAX=600L*1024*1024;
 File root(){return new File(ctx.getFilesDir(),slot.equals("A")?"models":"models-"+slot);}
 static void copy(InputStream in,File out,long max)throws Exception{try(InputStream r=in;OutputStream w=new FileOutputStream(out)){byte[] b=new byte[65536];long total=0;int n;while((n=r.read(b))!=-1){total+=n;if(total>max)throw new IOException("Dosya sınırı aşıldı");w.write(b,0,n);}}}
 static String hash(File f)throws Exception{MessageDigest d=MessageDigest.getInstance("SHA-256");try(InputStream in=new FileInputStream(f)){byte[] b=new byte[65536];int n;while((n=in.read(b))!=-1)d.update(b,0,n);}StringBuilder z=new StringBuilder();for(byte x:d.digest())z.append(String.format(Locale.US,"%02x",x&255));return z.toString();}
 static String read(File f)throws Exception{if(f.length()>1000000)throw new IOException("Manifest çok büyük");return new String(java.nio.file.Files.readAllBytes(f.toPath()),java.nio.charset.StandardCharsets.UTF_8);}
 File base()throws Exception{File dir=new File(root(),"builtin");if(!dir.exists()&&!dir.mkdirs())throw new IOException("Model dizini açılamadı");File model=new File(dir,"model.onnx"),mf=new File(dir,"manifest.json");String asset;try(InputStream in=ctx.getAssets().open("baseline/manifest.json")){ByteArrayOutputStream buf=new ByteArrayOutputStream();byte[] chunk=new byte[8192];int n;while((n=in.read(chunk))!=-1){if(buf.size()+n>1000000)throw new IOException("Manifest sınırı");buf.write(chunk,0,n);}asset=buf.toString("UTF-8");}boolean refresh=true;try{refresh=!model.isFile()||!mf.isFile()||!read(mf).equals(asset)||model.length()!=new JSONObject(asset).getLong("bytes");}catch(Exception ignored){}if(refresh){File temp=new File(dir,"model.tmp");copy(ctx.getAssets().open("baseline/model.onnx"),temp,MAX);if(!hash(temp).equals(new JSONObject(asset).getString("sha256"))){temp.delete();throw new IOException("Dahili model SHA256 uyuşmuyor");}if(model.exists()&&!model.delete())throw new IOException("Eski model silinemedi");if(!temp.renameTo(model))throw new IOException("Model kurulamadı");try(OutputStream o=new FileOutputStream(mf)){o.write(asset.getBytes(java.nio.charset.StandardCharsets.UTF_8));}}return dir;}
 File active()throws Exception{File user=new File(root(),"imported"),backup=new File(root(),"backup");if(!user.exists()&&backup.isDirectory()&&!backup.renameTo(user))throw new IOException("Eski model kurtarılamadı");if(user.isDirectory())return user;if(slot.equals("A"))return base();throw new IOException(slot+" modeli kurulmadı");}
 JSONObject check(File dir)throws Exception{JSONObject m=new JSONObject(read(new File(dir,"manifest.json")));File f=new File(dir,"model.onnx");if(!Arrays.asList("BTC","BCT").contains(m.optString("layout","BTC"))||m.getInt("sample_rate")!=16000||!m.getBoolean("normalize")||f.length()!=m.getLong("bytes")||f.length()<=0||f.length()>MAX||!hash(f).equals(m.getString("sha256")))throw new IOException("Model sözleşmesi veya SHA256 uyuşmuyor");
  JSONObject v=m.getJSONObject("vocab");int c=m.getInt("channels"),blank=m.getInt("blank");if(c<2||c>200||blank<0||blank>=c)throw new IOException("Kanal/blank geçersiz");boolean[] ids=new boolean[c];Iterator<String> it=v.keys();while(it.hasNext()){int k=v.getInt(it.next());if(k<0||k>=c||ids[k])throw new IOException("Vocab indeks hatası");ids[k]=true;}for(boolean z:ids)if(!z)throw new IOException("Eksik vocab");return m;}
 void install(InputStream in)throws Exception{File r=root();r.mkdirs();File stage=new File(r,"stage-"+UUID.randomUUID());if(!stage.mkdir())throw new IOException("Geçici klasör açılamadı");try{
  Set<String> seen=new HashSet<>();try(ZipInputStream z=new ZipInputStream(in)){ZipEntry e;while((e=z.getNextEntry())!=null){String n=e.getName();if(e.isDirectory()||!Arrays.asList("manifest.json","model.onnx","NOTICE.txt","LICENSE.txt").contains(n)||!seen.add(n))throw new IOException("Geçersiz ZIP içeriği");try(OutputStream w=new FileOutputStream(new File(stage,n))){byte[] b=new byte[65536];long total=0;int k;while((k=z.read(b))!=-1){total+=k;if(total>(n.endsWith(".onnx")?MAX:1000000))throw new IOException("ZIP sınırı");w.write(b,0,k);}}}}
  JSONObject m=check(stage);infer(stage,m,new short[3200]);File dest=new File(r,"imported"),backup=new File(r,"backup");delete(backup);if(dest.exists()&&!dest.renameTo(backup))throw new IOException("Eski model korunamadı");if(!stage.renameTo(dest)){backup.renameTo(dest);throw new IOException("Model etkinleştirilemedi");}delete(backup);
 }finally{delete(stage);}}
 static void delete(File f){if(f.isDirectory()){File[] a=f.listFiles();if(a!=null)for(File c:a)delete(c);}f.delete();}
 boolean installed(){return new File(root(),"imported").isDirectory()||new File(root(),"backup").isDirectory();}
 void reset(){delete(new File(root(),"imported"));delete(new File(root(),"backup"));}
 JSONObject analyze(short[] pcm)throws Exception{File d=active();return infer(d,check(d),pcm);}
 JSONObject infer(File dir,JSONObject m,short[] pcm)throws Exception{
  long start=android.os.SystemClock.elapsedRealtime();int channels=m.getInt("channels"),blank=m.getInt("blank");String[] names=new String[channels];JSONObject v=m.getJSONObject("vocab");Iterator<String> keys=v.keys();while(keys.hasNext()){String s=keys.next();names[v.getInt(s)]=s;}
  OrtEnvironment env=OrtEnvironment.getEnvironment();try(OrtSession.SessionOptions opts=new OrtSession.SessionOptions()){
   opts.setIntraOpNumThreads(2);opts.setInterOpNumThreads(1);
   try(OrtSession session=env.createSession(new File(dir,"model.onnx").getAbsolutePath(),opts);OnnxTensor tensor=OnnxTensor.createTensor(env,FloatBuffer.wrap(AudioData.normalized(pcm)),new long[]{1,pcm.length})){
    String input=m.getString("input"),output=m.getString("output");if(!session.getInputNames().equals(Collections.singleton(input))||!session.getOutputNames().contains(output))throw new IOException("ONNX giriş/çıkış sözleşmesi uyuşmuyor");
    try(OrtSession.Result result=session.run(Collections.singletonMap(input,tensor))){Object raw=result.get(output).orElseThrow(()->new IllegalStateException("Model çıktısı yok")).getValue();if(!(raw instanceof float[][][]))throw new IOException("Logits tipi hatalı");float[][][] arr=(float[][][])raw;if(arr.length!=1||arr[0].length==0)throw new IOException("Boş model sonucu");if(m.optString("layout","BTC").equals("BCT")){if(arr[0].length!=channels||arr[0][0].length==0)throw new IOException("BCT biçimi uyuşmuyor");float[][] b=new float[arr[0][0].length][channels];for(int j=0;j<channels;j++){if(arr[0][j].length!=b.length)throw new IOException("Düzensiz BCT");for(int i=0;i<b.length;i++)b[i][j]=arr[0][j][i];}arr=new float[][][]{b};}
     JSONArray tokens=new JSONArray();StringBuilder seq=new StringBuilder();int prev=-1,runStart=0;double sum=0;int cnt=0;int blanks=0;
     for(int i=0;i<=arr[0].length;i++){int best=-1;double prob=0;if(i<arr[0].length){float[] q=arr[0][i];if(q.length!=channels)throw new IOException("Logits kanal sayısı hatalı");best=0;for(int j=0;j<q.length;j++){if(!Float.isFinite(q[j]))throw new IOException("Geçersiz logits");if(q[j]>q[best])best=j;}double den=0;for(float j:q)den+=Math.exp(j-q[best]);prob=1/den;if(best==blank)blanks++;}
      if(best!=prev){if(prev>=0&&prev!=blank&&names[prev]!=null&&!names[prev].startsWith("[")&&!names[prev].startsWith("<")){tokens.put(new JSONObject().put("phone",names[prev]).put("frame_start",runStart).put("frame_end_exclusive",i).put("mean_uncalibrated_posterior",sum/Math.max(1,cnt)));if(seq.length()>0)seq.append(' ');seq.append(names[prev]);}prev=best;runStart=i;sum=0;cnt=0;}sum+=prob;cnt++;}
     return new JSONObject().put("slot",slot).put("model",m.optString("source","imported research model")).put("sha256",m.getString("sha256")).put("sequence",seq.toString()).put("tokens",tokens).put("blank_fraction",(double)blanks/arr[0].length).put("frames",arr[0].length).put("inference_ms",android.os.SystemClock.elapsedRealtime()-start).put("release_approved",false).put("scope","raw CTC; frame indices are not verified phone boundaries; no calibrated diagnosis");
    }
   }
  }
 }
}
