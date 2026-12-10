package com.wordquest.speechlab.research;
import android.content.Context;
import ai.onnxruntime.*;
import org.json.*;
import java.io.*;
import java.nio.LongBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.*;
import java.util.zip.*;
final class GrammarEngine {
 static final String MODEL="sentence_mixed_int8.onnx";
 static final String[] ORIGINAL={MODEL,"config.json","tokenizer.json","vocab.json","merges.txt","LAPSUS_ATTRIBUTION.md","LAPSUS_README.md"};
 static final Set<String> ALLOWED=new HashSet<>(Arrays.asList(MODEL,"config.json","tokenizer.json","vocab.json","merges.txt","LAPSUS_ATTRIBUTION.md","LAPSUS_README.md","manifest.json","fixtures.json","pack.json"));
 final Context ctx;GrammarEngine(Context c){ctx=c;}
 File root(){return new File(ctx.getFilesDir(),"grammar-private");}
 File active(){File r=root(),d=new File(r,"active"),b=new File(r,"backup");if(!d.exists()&&b.isDirectory())b.renameTo(d);return d;}
 boolean installed(){return new File(root(),"active").isDirectory()||new File(root(),"backup").isDirectory();}
 void reset(){PhoneEngine.delete(root());}
 static long cap(String n){return n.equals(MODEL)?300L*1024*1024:10L*1024*1024;}
 static JSONObject json(File d,String n)throws Exception{File f=new File(d,n);if(f.length()>cap(n)||!f.isFile())throw new IOException("grammar file");return new JSONObject(new String(Files.readAllBytes(f.toPath()),StandardCharsets.UTF_8));}
 static JSONObject check(File d)throws Exception{
  JSONObject m=json(d,"manifest.json"),p=json(d,"pack.json");
  if(m.getInt("schema")!=2||!m.getString("kind").equals("mobile_candidate")||m.getBoolean("release_eligible")||!m.getString("base_revision").equals("e2da8e2f811d1448a5b465c236feacd80ffbac7b")||!m.getString("dataset_revision").equals("bd5067e0378baa131417cdfd5608bdd2be41d079")||!m.getJSONObject("sentence").getBoolean("passed"))throw new IOException("grammar provenance");
  if(!p.getString("private_revision").equals("8ef006dd9947b63c458c68d3500012bf4f5b4dd1")||!p.getString("manifest_sha256").equals(PhoneEngine.hash(new File(d,"manifest.json")))||!p.getString("fixtures_sha256").equals(PhoneEngine.hash(new File(d,"fixtures.json"))))throw new IOException("pack integrity");
  JSONObject q=m.getJSONObject("exports").getJSONObject("mixed"),dev=q.getJSONObject("dev");if(!q.getBoolean("quality_gate_pass")||!q.getString("variant").equals("all_channel")||Math.abs(q.getDouble("threshold")-.43)>1e-6||dev.getDouble("precision")<.95||dev.getDouble("recall")<.5)throw new IOException("grammar gate");
  JSONObject fs=m.getJSONObject("files");if(fs.length()!=ORIGINAL.length)throw new IOException("grammar manifest inventory");
  for(String n:ORIGINAL){JSONObject a=fs.getJSONObject(n);File f=new File(d,n);if(!f.isFile()||f.length()<=0||f.length()>cap(n)||f.length()!=a.getLong("bytes")||!PhoneEngine.hash(f).equals(a.getString("sha256")))throw new IOException("grammar SHA256 "+n);}
  return m;
 }
 static GrammarTokenizer tokenizer(File d)throws Exception{
  JSONObject v=json(d,"vocab.json");Map<String,Integer> vocab=new HashMap<>(),merges=new HashMap<>();Iterator<String> it=v.keys();while(it.hasNext()){String k=it.next();vocab.put(k,v.getInt(k));}
  try(BufferedReader r=new BufferedReader(new InputStreamReader(new FileInputStream(new File(d,"merges.txt")),StandardCharsets.UTF_8))){String l;while((l=r.readLine())!=null){if(l.startsWith("#version:")||l.trim().isEmpty())continue;String[] a=l.split(" ",-1);if(a.length!=2||a[0].isEmpty()||a[1].isEmpty()||merges.put(l,merges.size())!=null)throw new IOException("grammar merges");}}
  return new GrammarTokenizer(vocab,merges);
 }
 static double infer(OrtEnvironment env,OrtSession s,int[] ids)throws Exception{
  long[] x=new long[ids.length],mask=new long[ids.length];for(int i=0;i<ids.length;i++){x[i]=ids[i];mask[i]=1;}
  if(!s.getInputNames().equals(new HashSet<>(Arrays.asList("input_ids","attention_mask")))||!s.getOutputNames().equals(Collections.singleton("logits")))throw new IOException("grammar ONNX ABI");
  try(OnnxTensor a=OnnxTensor.createTensor(env,LongBuffer.wrap(x),new long[]{1,x.length});OnnxTensor b=OnnxTensor.createTensor(env,LongBuffer.wrap(mask),new long[]{1,x.length})){
   Map<String,OnnxTensor> in=new HashMap<>();in.put("input_ids",a);in.put("attention_mask",b);
   try(OrtSession.Result r=s.run(in)){Object o=r.get(0).getValue();if(!(o instanceof float[])||((float[])o).length!=1)throw new IOException("grammar output");double z=((float[])o)[0];if(!Double.isFinite(z))throw new IOException("grammar score");return z>=0?1/(1+Math.exp(-z)):Math.exp(z)/(1+Math.exp(z));}
  }
 }
 static void fixtures(File d)throws Exception{
  GrammarTokenizer tok=tokenizer(d);JSONArray f=json(d,"fixtures.json").getJSONArray("fixtures");if(f.length()<9||f.length()>40)throw new IOException("fixture count");
  OrtEnvironment env=OrtEnvironment.getEnvironment();try(OrtSession.SessionOptions o=new OrtSession.SessionOptions()){o.setIntraOpNumThreads(2);o.setInterOpNumThreads(1);try(OrtSession s=env.createSession(new File(d,MODEL).getAbsolutePath(),o)){
   for(int i=0;i<f.length();i++){JSONObject r=f.getJSONObject(i);int[] a=tok.encode(r.getString("text"));JSONArray b=r.getJSONArray("ids");if(a.length!=b.length())throw new IOException("BPE length parity");for(int j=0;j<a.length;j++)if(a[j]!=b.getInt(j))throw new IOException("BPE ID parity");double p=infer(env,s,a),expected=r.getDouble("probability");if(Math.abs(p-expected)>.025||((p>=.43)!=(expected>=.43)&&Math.abs(expected-.43)>.005))throw new IOException("grammar numeric parity");}
  }}
 }
 void install(InputStream in)throws Exception{
  File root=root();if(!root.isDirectory()&&!root.mkdirs())throw new IOException("grammar directory");File stage=new File(root,"stage-"+UUID.randomUUID());if(!stage.mkdir())throw new IOException("grammar staging");
  try{Set<String> seen=new HashSet<>();long total=0;try(ZipInputStream z=new ZipInputStream(in)){ZipEntry e;while((e=z.getNextEntry())!=null){String n=e.getName();if(e.isDirectory()||!ALLOWED.contains(n)||!seen.add(n))throw new IOException("grammar ZIP entry");try(OutputStream out=new FileOutputStream(new File(stage,n))){byte[] b=new byte[65536];int k;long size=0;while((k=z.read(b))!=-1){size+=k;total+=k;if(size>cap(n)||total>340L*1024*1024)throw new IOException("grammar ZIP limit");out.write(b,0,k);}}}}if(!seen.equals(ALLOWED))throw new IOException("incomplete ZIP");check(stage);fixtures(stage);File dest=active(),backup=new File(root,"backup");PhoneEngine.delete(backup);if(dest.exists()&&!dest.renameTo(backup))throw new IOException("backup");if(!stage.renameTo(dest)){backup.renameTo(dest);throw new IOException("activate");}PhoneEngine.delete(backup);
  }finally{PhoneEngine.delete(stage);}
 }
 JSONObject analyze(String text,boolean audio)throws Exception{
  long t=android.os.SystemClock.elapsedRealtime();File d=active();JSONObject m=check(d);int[] ids=tokenizer(d).encode(text);double p;OrtEnvironment env=OrtEnvironment.getEnvironment();try(OrtSession.SessionOptions o=new OrtSession.SessionOptions()){o.setIntraOpNumThreads(2);o.setInterOpNumThreads(1);try(OrtSession s=env.createSession(new File(d,MODEL).getAbsolutePath(),o)){p=infer(env,s,ids);}}
  JSONObject q=m.getJSONObject("exports").getJSONObject("mixed");double th=q.getDouble("threshold");
  return new JSONObject().put("source","Team2 private GrammarLab mixed INT8").put("model_sha256",m.getJSONObject("files").getJSONObject(MODEL).getString("sha256")).put("text",text).put("origin",audio?"Moonshine transcript; ASR errors possible":"manual").put("sentence_error_score_uncalibrated",p).put("synthetic_gate_candidate",p>=th).put("threshold",th).put("synthetic_dev",q.getJSONObject("dev")).put("tokens",ids.length).put("action","abstain").put("elapsed_ms",android.os.SystemClock.elapsedRealtime()-t).put("scope","ASCII English sentence detection only; synthetic benchmark; no localization or correction; not validated on real learners").put("release_approved",false);
 }
}
