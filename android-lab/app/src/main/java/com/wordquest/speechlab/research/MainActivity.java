package com.wordquest.speechlab.research;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.res.ColorStateList;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.media.*;
import android.net.Uri;
import android.os.*;
import android.speech.*;
import android.speech.tts.TextToSpeech;
import android.view.*;
import android.widget.*;
import org.json.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicBoolean;

public final class MainActivity extends Activity {
 static final int MIC=71,WAV=72,MODEL=73,EXPORT=74,MODEL_B=75,MODEL_C=76,GRAMMAR_PACK=77;
 static final int BG=0xfff5f3fa,INK=0xff222038,PURPLE=0xff6242a4,MUTED=0xff605b70;
 final ExecutorService worker=Executors.newSingleThreadExecutor();
 final AtomicBoolean recording=new AtomicBoolean(false);
 volatile boolean busy=false; boolean listening=false,ttsReady=false,destroyed=false; int recognitionGeneration=0;
 short[] pcm; JSONObject phoneme,asr,report,comparison,turnResult,qualityResult,lenaVoiceResult,stressResult,moonResult,languageResult,vadResult,grammarResult; String error="",recordOrigin=""; long recognizeAt;
 LinearLayout body,bar;TextView status,signal,phones,conversation,models;EditText expected,utterance;
 Button capture,stop,analyze,asrButton,play,save,importModel,resetModel,export,ask,read;
 Spinner accent,format;TextToSpeech tts;SpeechRecognizer sr;AudioTrack playback;
 PhoneEngine engine,engineB,engineC; TurnEngine turnEngine; VadEngine vadEngine; TextView vadView; Button vadButton; QualityEngine qualityEngine; LenaVoiceEngine lenaEngine; StressEngine stressEngine; MoonEngine moonEngine; LanguageEngine languageEngine; GrammarEngine grammarEngine; TextView grammarView; Button grammarImport,grammarReset,grammarButton,grammarAudio; TextView languageView; EditText languageText; Button languageButton,languageFromAudio; Button moonButton; TextView moonView; TextView stressView; EditText stressStart,stressEnd; Button stressButton; TextView lenaVoiceView; Button neuralSpeak; Spinner voiceRate; volatile int voiceGeneration=0; TextView comparisons,turnView,qualityView; Button compareButton,turnButton,qualityButton; String pendingName,pendingMime;byte[] pendingBytes;
 final String[] prompts={"I saw three sheep.","The bed is bad.","What did you do yesterday?","Tell me about your favourite place."};
 int promptIndex=0,mode=0; String lastTranscript="";
 @Override public void onCreate(Bundle state){super.onCreate(state);getWindow().setStatusBarColor(PURPLE);getWindow().setNavigationBarColor(BG);engine=new PhoneEngine(getApplicationContext());engineB=new PhoneEngine(getApplicationContext(),"B");engineC=new PhoneEngine(getApplicationContext(),"C");turnEngine=new TurnEngine(getApplicationContext());vadEngine=new VadEngine(getApplicationContext());qualityEngine=new QualityEngine(getApplicationContext());lenaEngine=new LenaVoiceEngine(getApplicationContext());stressEngine=new StressEngine(getApplicationContext());moonEngine=new MoonEngine(getApplicationContext());languageEngine=new LanguageEngine(getApplicationContext());grammarEngine=new GrammarEngine(getApplicationContext());build();tts=new TextToSpeech(this,result->{if(!destroyed){ttsReady=result==TextToSpeech.SUCCESS;render();}});render();}
 int dp(float x){return Math.round(x*getResources().getDisplayMetrics().density);}
 TextView txt(String s,int size,int color){TextView t=new TextView(this);t.setText(s);t.setTextSize(size);t.setTextColor(color);t.setLineSpacing(dp(3),1);return t;}
 GradientDrawable rounded(int color,int r){GradientDrawable g=new GradientDrawable();g.setColor(color);g.setCornerRadius(dp(r));return g;}
 LinearLayout vertical(){LinearLayout l=new LinearLayout(this);l.setOrientation(LinearLayout.VERTICAL);return l;}
 LinearLayout card(String title,String sub){LinearLayout l=vertical();l.setPadding(dp(16),dp(15),dp(16),dp(15));l.setBackground(rounded(Color.WHITE,18));LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(-1,-2);p.bottomMargin=dp(12);body.addView(l,p);TextView t=txt(title,19,INK);t.setTypeface(null,Typeface.BOLD);l.addView(t);if(!sub.isEmpty()){TextView st=txt(sub,13,MUTED);l.addView(st);}return l;}
 void pad(LinearLayout l,View v){LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(-1,-2);p.topMargin=dp(8);l.addView(v,p);}
 Button button(LinearLayout l,String title,Runnable r){Button b=new Button(this);b.setAllCaps(false);b.setText(title);b.setTextColor(Color.WHITE);b.setBackgroundTintList(ColorStateList.valueOf(PURPLE));b.setMinHeight(dp(46));pad(l,b);b.setOnClickListener(v->r.run());return b;}
 EditText edit(LinearLayout l,String value,String hint){EditText e=new EditText(this);e.setText(value);e.setHint(hint);e.setTextSize(15);e.setTextColor(INK);e.setSingleLine(false);pad(l,e);return e;}
 Spinner spin(LinearLayout l,String[] values){Spinner s=new Spinner(this);ArrayAdapter<String> a=new ArrayAdapter<>(this,android.R.layout.simple_spinner_dropdown_item,values);s.setAdapter(a);pad(l,s);return s;}
 void build(){
  ScrollView sc=new ScrollView(this);sc.setFillViewport(true);sc.setBackgroundColor(BG);
  LinearLayout outer=vertical();outer.setGravity(Gravity.CENTER_HORIZONTAL);outer.setPadding(dp(14),dp(12),dp(14),dp(28));sc.addView(outer,new ScrollView.LayoutParams(-1,-2));body=vertical();
  outer.addView(body,new LinearLayout.LayoutParams(-1,-2));outer.addOnLayoutChangeListener((v,l,t,r,b,ol,ot,or,ob)->{int w=Math.max(1,Math.min(r-l-v.getPaddingLeft()-v.getPaddingRight(),dp(820)));if(body.getLayoutParams().width!=w){body.getLayoutParams().width=w;body.requestLayout();}});setContentView(sc);sc.setOnApplyWindowInsetsListener((v,i)->{v.setPadding(i.getSystemWindowInsetLeft(),i.getSystemWindowInsetTop(),i.getSystemWindowInsetRight(),i.getSystemWindowInsetBottom());return i;});sc.requestApplyInsets();
  TextView title=txt("SpeechLab & Lena",28,INK);title.setTypeface(null,Typeface.BOLD);body.addView(title);
  body.addView(txt("FULL LAB / AŞAMALI ARAŞTIRMA",12,PURPLE));
  status=txt("",14,MUTED);pad(body,status);
  LinearLayout nav=card("Test modu","İki ekip bağımsız; hazır olmayan modeller işaretlenir.");
  RadioGroup rg=new RadioGroup(this);String[] modes={"SpeechLab · Telaffuz","Lena · Konuşma","Birleşik test · Ayrı kayıt oturumları"};
  for(int i=0;i<modes.length;i++){RadioButton r=new RadioButton(this);r.setId(100+i);r.setText(modes[i]);r.setTextColor(INK);rg.addView(r);}rg.check(100);pad(nav,rg);
  LinearLayout a=card("01  Ses ve fonem laboratuvarı","Gerçek PCM kayıt, yerel ONNX analizi. Kesin fonem teşhisi değildir.");
  utterance=edit(a,prompts[0],"Okunacak cümle (isteğe bağlı)");
  expected=edit(a,"AY S AO TH R IY SH IY P","Beklenen ARPAbet dizisi; elle düzenle");
  button(a,"Sonraki örnek cümle",()->{promptIndex=(promptIndex+1)%prompts.length;utterance.setText(prompts[promptIndex]);expected.setText(promptIndex==0?"AY S AO TH R IY SH IY P":promptIndex==1?"DH AH B EH D IH Z B AE D":"");});
  capture=button(a,"Mikrofonla kaydet",()->mic(false));
  stop=button(a,"Kaydı durdur",()->{recording.set(false);render();});
  button(a,"PCM WAV dosyası seç",()->{if(!busy&&!recording.get()&&!listening)open(WAV,"audio/*");});
  play=button(a,"Kaydı dinle",this::playAudio);
  save=button(a,"Kaydı WAV olarak dışa aktar",()->{if(pcm!=null)create("speechlab-record.wav","audio/wav",AudioData.wav(pcm));});
  signal=txt("Henüz kayıt yok.",14,INK);pad(a,signal);
  analyze=button(a,"Gerçek fonem analizi",this::analyzeAudio);
  phones=txt("Henüz analiz yok.",15,INK);pad(a,phones);
  compareButton=button(a,"A / B / C — aynı kayıt karşılaştır",this::compareAudio);comparisons=txt("Henüz karşılaştırma yok.",14,INK);pad(a,comparisons);
  qualityButton=button(a,"V7 DNSMOS — aynı kaydın ses kalitesi",this::analyzeQuality);qualityView=txt("Henüz kalite analizi yok.",14,INK);pad(a,qualityView);
  stressStart=edit(a,"0","İki heceli hedef kelime başlangıcı (sn)");stressEnd=edit(a,"","Hedef kelime bitişi (sn; boşsa kayıt sonu)");
  moonButton=button(a,"V7 Moonshine — aynı kaydı yazıya çevir",this::analyzeMoon);moonView=txt("Henüz aynı kayıt ASR yok.",14,INK);pad(a,moonView);
  stressButton=button(a,"StressLab — iki heceli kelime vurgusu",this::analyzeStress);stressView=txt("Hedef kelimenin sınırlarını elle gir. Araştırma modeli; tüm cümleye uygulanmaz.",14,INK);pad(a,stressView);
  LinearLayout b=card("02  Lena konuşma laboratuvarı","Android yerel ASR / TTS ve V7 Smart Turn araştırma kolu. Özel ASR, gramer ve Lena sesi henüz aktarılmadı.");
  accent=spin(b,new String[]{"US · Amerikan İngilizcesi","UK · Britanya İngilizcesi"});
  read=button(b,"Sistem TTS — örnek cümle",()->speak(utterance.getText().toString()));
  voiceRate=spin(b,new String[]{"0.85 · Yavaş","1.0 · Doğal","1.15 · Hızlı"});voiceRate.setSelection(1);
  neuralSpeak=button(b,"Lena Kokoro FP32 — çevrimdışı seslendir",this::neuralVoice);
  lenaVoiceView=txt("Lena Nicole (US) / Emma (UK) — araştırma sesi.",14,INK);pad(b,lenaVoiceView);
  asrButton=button(b,"Yerel konuşma tanıma",()->mic(true));
  languageText=edit(b,"","V7: İngilizce veya Türkçe niyet metni; gramer yalnız İngilizce");
  languageButton=button(b,"V7 — niyet ve gramer kanıtı",()->analyzeLanguage(false));
  languageFromAudio=button(b,"Moonshine metnini analiz et",()->analyzeLanguage(true));
  languageView=txt("Henüz dil analizi yok. Öğretmen teşhisi değildir.",14,INK);pad(b,languageView);
  grammarImport=button(b,"Özel GrammarLab araştırma ZIP'i yükle",()->open(GRAMMAR_PACK,"application/zip"));grammarReset=button(b,"Özel GrammarLab paketini kaldır",()->{grammarResult=null;task("GrammarLab kaldırılıyor",()->{grammarEngine.reset();return null;});});
  grammarButton=button(b,"Gelişmiş GrammarLab — İngilizce metin",()->analyzeGrammar(false));grammarAudio=button(b,"Gelişmiş GrammarLab — Moonshine metni",()->analyzeGrammar(true));grammarView=txt("Özel model paketi gerekli. Yalnızca ASCII İngilizce, cümle düzeyi hata adayı.",14,INK);pad(b,grammarView);
  button(b,"Konuşma tanımayı durdur",()->{if(sr!=null&&listening)sr.stopListening();});
  ask=button(b,"Lena test sorusu",()->{if(!busy&&!recording.get()&&!listening){promptIndex=(promptIndex+1)%prompts.length;speak(prompts[promptIndex]);conversation.setText("Lena kontrol sorusu: "+prompts[promptIndex]+"\nYanıt için yerel konuşma tanımayı başlat.");}});
  conversation=txt("Henüz transkript yok.",15,INK);pad(b,conversation);
  turnButton=button(b,"V7 Smart Turn — mevcut kaydın bitiş olasılığı",this::analyzeTurn);turnView=txt("Henüz bitiş analizi yok.",14,INK);pad(b,turnView);
  vadButton=button(b,"V7 Silero — aynı kayıtta konuşma bölgeleri",this::analyzeVad);vadView=txt("Henüz VAD analizi yok.",14,INK);pad(b,vadView);
  LinearLayout c=card("03  Motorlar ve rapor","Model dosyaları uygulamadan bağımsız güncellenebilir.");
  models=txt("",14,INK);pad(c,models);
  importModel=button(c,"Güvenilir ONNX model ZIP'i içe aktar",()->{if(!busy&&!recording.get()&&!listening)open(MODEL,"application/zip");});
  resetModel=button(c,"A: dahili kontrol modeline dön",()->task("Model sıfırlanıyor",()->{engine.reset();phoneme=null;comparison=null;return null;}));
  button(c,"B: güvenilir model ZIP seç",()->{if(!busy&&!recording.get()&&!listening)open(MODEL_B,"application/zip");});
  button(c,"C: güvenilir model ZIP seç",()->{if(!busy&&!recording.get()&&!listening)open(MODEL_C,"application/zip");});
  button(c,"B ve C modellerini kaldır",()->task("Modeller kaldırılıyor",()->{engineB.reset();engineC.reset();comparison=null;return null;}));
  format=spin(c,new String[]{"JSON · tam rapor","CSV · fonem kareleri","TXT · okunabilir rapor"});
  export=button(c,"Test raporunu dışa aktar",this::exportReport);
  rg.setOnCheckedChangeListener((g,id)->{mode=id-100;a.setVisibility(mode==1?View.GONE:View.VISIBLE);b.setVisibility(mode==0?View.GONE:View.VISIBLE);});
  b.setVisibility(View.GONE);
 }
 void render(){if(destroyed||status==null)return;
  String st=recording.get()?"Kayıt sürüyor":listening?"Konuşma tanıma sürüyor":busy?"İşlem sürüyor":"Hazır";
  status.setText(st+(error.isEmpty()?"":"\nHata / durum: "+error));
  boolean free=!busy&&!recording.get()&&!listening;
  capture.setEnabled(free);stop.setEnabled(recording.get());analyze.setEnabled(free&&pcm!=null&&pcm.length>=1600&&pcm.length<=160000);
  compareButton.setEnabled(free&&pcm!=null&&pcm.length>=1600&&pcm.length<=160000);turnButton.setEnabled(free&&pcm!=null&&pcm.length>=1600&&pcm.length<=160000);vadButton.setEnabled(free&&pcm!=null&&pcm.length>=512&&pcm.length<=160000);qualityButton.setEnabled(free&&pcm!=null&&pcm.length>=1600&&pcm.length<=160000);stressButton.setEnabled(free&&pcm!=null&&pcm.length>=2880);moonButton.setEnabled(free&&pcm!=null&&pcm.length>=1600&&pcm.length<=160000);play.setEnabled(free&&pcm!=null);save.setEnabled(free&&pcm!=null);importModel.setEnabled(free);resetModel.setEnabled(free);asrButton.setEnabled(free);languageButton.setEnabled(free);languageFromAudio.setEnabled(free&&moonResult!=null);grammarImport.setEnabled(free);grammarReset.setEnabled(free&&grammarEngine.installed());grammarButton.setEnabled(free&&grammarEngine.installed());grammarAudio.setEnabled(free&&grammarEngine.installed()&&moonResult!=null);read.setEnabled(free&&ttsReady);ask.setEnabled(free&&ttsReady);neuralSpeak.setEnabled(free);export.setEnabled(free);
  if(pcm!=null)signal.setText(String.format(Locale.US,"Kaynak: %s\nSüre: %.2f s · 16 kHz mono\nRMS: %.4f · Kırpılma: %.2f%%\nONNX sınırı: 0,1–10 saniye",recordOrigin,pcm.length/16000.,AudioData.rms(pcm),AudioData.clipped(pcm)*100));
  else signal.setText("Henüz ses kaydı yok.");
  if(phoneme!=null){String s=phoneme.optString("kind").equals("frame_classifier")?"Kare sınıfları (JSON raporunda)":phoneme.optString("sequence","");phones.setText("A motoru — "+phoneme.optString("kind","ctc")+"\n"+(s.isEmpty()?"(Fonem üretilmedi)":s)+"\n"+phoneme.optString("alignment_text","")+"\nSüre: "+phoneme.optLong("inference_ms")+" ms · Blank: "+(phoneme.isNull("blank_fraction")?"uygulanamaz":String.format(Locale.US,"%.1f%%",100*phoneme.optDouble("blank_fraction")))+"\nKesin teşhis: BELİRSİZ / KALİBRASYON YOK");}
  else phones.setText("Henüz analiz yok.");
  comparisons.setText(comparison==null?"Henüz karşılaştırma yok.":comparison.toString());
  turnView.setText(turnResult==null?"Henüz bitiş analizi yok.":turnResult.toString());vadView.setText(vadResult==null?"Henüz VAD analizi yok.":vadResult.toString());
  qualityView.setText(qualityResult==null?"Henüz kalite analizi yok.":qualityResult.toString());
  moonView.setText(moonResult==null?"Henüz aynı kayıt ASR yok.":moonResult.toString());
  languageView.setText(languageResult==null?"Henüz dil analizi yok.":languageResult.toString());grammarView.setText(grammarResult==null?(grammarEngine.installed()?"Özel GrammarLab paketi kurulu; kesin teşhis yok.":"Özel GrammarLab paketi gerekli.") : grammarResult.toString());
  stressView.setText(stressResult==null?"Hedef kelimenin sınırlarını elle gir. İki heceli vurgu araştırması.":stressResult.toString());
  lenaVoiceView.setText(lenaVoiceResult==null?"Lena Nicole (US) / Emma (UK) — araştırma sesi.":lenaVoiceResult.toString());
  models.setText("A: "+(engine.installed()?"İçe aktarılan ONNX":"Dahili HuBERT ONNX kontrol modeli")+"\nB: "+(engineB.installed()?"model içe aktarıldı":"model bekleniyor")+"\nC: "+(engineC.installed()?"model içe aktarıldı":"model bekleniyor")+"\nDecisionLab D0: referans hizalı ham kanıt; özel karar modeli aktarılmadı / StressLab: mobil iki heceli araştırma kolu\nV7 Smart Turn: 0,50 ve 0,67 eşik karşılaştırması; Silero VAD: kayıt bölgeleri; Moonshine: aynı kayıt çevrimdışı ASR\nLena: Android yerel ASR ve sistem TTS ("+(ttsReady?"hazır":"bekleniyor")+")\nV7: mobil niyet / İngilizce sentetik gramer kanıtı; otomatik düzeltme yok. Lena Kokoro FP32: paketli\nKesin teşhis veya yayın onayı: YOK");
 }
 interface Work {Object go()throws Exception;}
 void task(String message,Work work){if(busy||recording.get()||listening)return;busy=true;error=message;render();worker.execute(()->{String problem="";try{work.go();}catch(Exception|LinkageError|OutOfMemoryError e){problem=e.getClass().getSimpleName()+": "+String.valueOf(e.getMessage());}String out=problem;runOnUiThread(()->{busy=false;error=out;render();});});}
 void mic(boolean speech){if(busy||recording.get()||listening)return;if(checkSelfPermission(Manifest.permission.RECORD_AUDIO)!=PackageManager.PERMISSION_GRANTED){requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO},speech?MIC+1:MIC);return;}if(speech)recognize();else startRecord();}
 @Override public void onRequestPermissionsResult(int r,String[] p,int[] g){super.onRequestPermissionsResult(r,p,g);if(g.length>0&&g[0]==PackageManager.PERMISSION_GRANTED){if(r==MIC)startRecord();else if(r==MIC+1)recognize();}else{error="Mikrofon izni verilmedi";render();}}
 void startRecord(){if(busy||listening||!recording.compareAndSet(false,true))return;busy=true;error="";phoneme=null;comparison=null;turnResult=null;vadResult=null;qualityResult=null;stressResult=null;moonResult=null;languageResult=null;grammarResult=null;pcm=null;stopPlayback();if(tts!=null)tts.stop();render();worker.execute(()->{
  AudioRecord rec=null;String fail="";short[] done=null;try{int size=AudioRecord.getMinBufferSize(16000,AudioFormat.CHANNEL_IN_MONO,AudioFormat.ENCODING_PCM_16BIT);if(size<=0)throw new IOException("Mikrofon biçimi desteklenmiyor");
   rec=new AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION,16000,AudioFormat.CHANNEL_IN_MONO,AudioFormat.ENCODING_PCM_16BIT,Math.max(size,6400));if(rec.getState()!=AudioRecord.STATE_INITIALIZED)throw new IOException("Mikrofon açılamadı");short[] all=new short[AudioData.MAX];int n=0;rec.startRecording();
   while(recording.get()&&n<all.length){int k=rec.read(all,n,Math.min(1600,all.length-n));if(k<0)throw new IOException("AudioRecord "+k);n+=k;}if(n>=1600)done=Arrays.copyOf(all,n);else fail="Kayıt çok kısa";
  }catch(Exception e){fail=e.getClass().getSimpleName()+": "+e.getMessage();}finally{if(rec!=null){try{rec.stop();}catch(Exception ignored){}rec.release();}}
  final short[] data=done;final String msg=fail;runOnUiThread(()->{recording.set(false);busy=false;pcm=data;recordOrigin="Mikrofon";error=msg;render();});
 });}
 void stopPlayback(){if(playback!=null){try{playback.stop();}catch(Exception ignored){}playback.release();playback=null;}}
 void playAudio(){if(pcm==null||busy||recording.get()||listening)return;try{stopPlayback();if(tts!=null)tts.stop();playback=new AudioTrack.Builder().setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build()).setAudioFormat(new AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_16BIT).setSampleRate(16000).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build()).setBufferSizeInBytes(pcm.length*2).setTransferMode(AudioTrack.MODE_STATIC).build();int n=playback.write(pcm,0,pcm.length);if(n!=pcm.length)throw new IOException("Çalma tamponu hatası");playback.play();}catch(Exception e){error="Ses çalma: "+e.getMessage();stopPlayback();render();}}
 void compareAudio(){if(pcm==null||AudioData.rms(pcm)<.0005)return;short[] data=pcm.clone();String reference=expected.getText().toString().trim();comparison=null;task("A/B/C aynı kayıt çalıştırılıyor",()->{JSONObject all=new JSONObject();for(PhoneEngine e:new PhoneEngine[]{engine,engineB,engineC}){try{JSONObject p=e.analyze(data,reference);p.put("alignment_text",p.optString("kind").equals("frame_classifier")?"CTC olmayan kare sınıflandırıcısı; dizi hizalaması yok.":alignment(reference,p.optString("sequence")));all.put(e.slot,p);}catch(Exception|LinkageError|OutOfMemoryError ex){all.put(e.slot,new JSONObject().put("available",false).put("reason",ex.getClass().getSimpleName()+": "+String.valueOf(ex.getMessage())));}}comparison=all;return null;});}
 void analyzeGrammar(boolean fromAudio){String text=fromAudio?(moonResult==null?"":moonResult.optString("transcript","")):languageText.getText().toString().trim();if(text.isEmpty()||text.length()>500){error="GrammarLab: 1–500 ASCII İngilizce karakter.";render();return;}grammarResult=null;task("Özel GrammarLab cümle modeli",()->{lenaEngine.close();moonEngine.close();grammarResult=grammarEngine.analyze(text,fromAudio);return null;});}
 void analyzeLanguage(boolean fromAudio){String text=fromAudio?(moonResult==null?"":moonResult.optString("transcript","")):languageText.getText().toString().trim();if(text.isEmpty()||text.length()>500){error="Dil analizi için 1–500 karakter gir.";render();return;}languageResult=null;task("V7 dil modelleri",()->{languageResult=languageEngine.analyze(text,fromAudio);return null;});}
 void analyzeMoon(){if(pcm==null||AudioData.rms(pcm)<.0005)return;short[] data=pcm.clone();String prompt=utterance.getText().toString().trim();moonResult=null;languageResult=null;grammarResult=null;task("Moonshine aynı kayıt ASR",()->{lenaEngine.close();moonResult=moonEngine.analyze(data,prompt);return null;});}
 void analyzeStress(){if(pcm==null)return;final int lo,hi;try{double a=Double.parseDouble(stressStart.getText().toString().trim().replace(',','.')),b=stressEnd.getText().toString().trim().isEmpty()?pcm.length/16000.:Double.parseDouble(stressEnd.getText().toString().trim().replace(',','.'));if(!Double.isFinite(a)||!Double.isFinite(b)||a<0||b>pcm.length/16000.||b-a<.18||b-a>2.)throw new IllegalArgumentException();lo=(int)Math.round(a*16000);hi=(int)Math.round(b*16000);}catch(Exception e){error="Geçerli kelime aralığı gir (0,18–2 saniye, kayıt içinde).";render();return;}short[] data=Arrays.copyOfRange(pcm,lo,hi);stressResult=null;task("StressLab mobil araştırma modeli",()->{stressResult=stressEngine.analyze(data).put("start_s",lo/16000.).put("end_s",hi/16000.);return null;});}
 void analyzeQuality(){if(pcm==null||AudioData.rms(pcm)<.0005)return;short[] data=pcm.clone();qualityResult=null;task("DNSMOS çalıştırılıyor",()->{qualityResult=qualityEngine.analyze(data);return null;});}
 void analyzeVad(){if(pcm==null||pcm.length<512||pcm.length>160000)return;short[] data=pcm.clone();vadResult=null;task("Silero VAD çalıştırılıyor",()->{vadResult=vadEngine.analyze(data);return null;});}
 void analyzeTurn(){if(pcm==null||AudioData.rms(pcm)<.0005)return;short[] data=pcm.clone();turnResult=null;task("Smart Turn çalıştırılıyor",()->{turnResult=turnEngine.analyze(data);return null;});}
 void analyzeAudio(){if(pcm==null||pcm.length<1600||pcm.length>160000)return;short[] data=pcm.clone();String reference=expected.getText().toString().trim();if(AudioData.rms(data)<.0005){error="Kayıt çok sessiz; teşhis yapılmadı";render();return;}phoneme=null;task("ONNX çalıştırılıyor",()->{JSONObject p=engine.analyze(data,reference);p.put("expected_arpabet",reference);p.put("alignment_text",p.optString("kind").equals("frame_classifier")?"CTC olmayan kare sınıflandırıcısı; dizi hizalaması yok.":alignment(reference,p.optString("sequence")));phoneme=p;return null;});}
 static String alignment(String ref,String hyp){if(ref.trim().isEmpty())return "Beklenen dizi girilmedi.";String[] a=ref.toUpperCase(Locale.US).split("\\s+"),b=hyp.trim().isEmpty()?new String[0]:hyp.toUpperCase(Locale.US).split("\\s+");if(a.length>256||b.length>512)return "Dizi fazla uzun.";int[][] d=new int[a.length+1][b.length+1];for(int i=0;i<=a.length;i++)d[i][0]=i;for(int j=0;j<=b.length;j++)d[0][j]=j;for(int i=1;i<=a.length;i++)for(int j=1;j<=b.length;j++)d[i][j]=Math.min(Math.min(d[i-1][j]+1,d[i][j-1]+1),d[i-1][j-1]+(a[i-1].equals(b[j-1])?0:1));return "Beklenen: "+ref+"\nDizi düzenleme uzaklığı: "+d[a.length][b.length]+" (ham fark; kesin hata değil)";}
 Locale locale(){return accent.getSelectedItemPosition()==0?Locale.US:Locale.UK;}
 void neuralVoice(){if(busy||recording.get()||listening)return;String text=utterance.getText().toString().trim();if(text.isEmpty()||text.length()>300){error="Lena: 1–300 karakter arası metin gir";render();return;}boolean us=locale().equals(Locale.US);float speed=new float[]{.85f,1f,1.15f}[voiceRate.getSelectedItemPosition()];int generation=++voiceGeneration;stopPlayback();if(tts!=null)tts.stop();lenaVoiceResult=null;
  task("Lena Kokoro ses üretiyor",()->{moonEngine.close();LenaVoiceEngine.Output o=lenaEngine.generate(text,us,speed);lenaVoiceResult=o.report;runOnUiThread(()->{if(destroyed||generation!=voiceGeneration||isFinishing())return;try{stopPlayback();playback=new AudioTrack.Builder().setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build()).setAudioFormat(new AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_16BIT).setSampleRate(24000).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build()).setBufferSizeInBytes(o.pcm.length*2).setTransferMode(AudioTrack.MODE_STATIC).build();if(playback.write(o.pcm,0,o.pcm.length)!=o.pcm.length)throw new IOException("Lena playback buffer");playback.play();}catch(Exception e){stopPlayback();try{lenaVoiceResult.put("playback_error",String.valueOf(e.getMessage()));}catch(JSONException ignored){}}});return null;});
 }
 void speak(String s){if(!ttsReady||s.trim().isEmpty()||listening||recording.get()||busy)return;stopPlayback();int support=tts.setLanguage(locale());if(support<TextToSpeech.LANG_AVAILABLE){error="Seçilen TTS dili yüklü değil";render();return;}tts.setSpeechRate(.92f);if(tts.speak(s,TextToSpeech.QUEUE_FLUSH,null,"speechlab-"+SystemClock.elapsedRealtime())==TextToSpeech.ERROR){error="TTS çalıştırılamadı";render();}}
 void recognize(){if(Build.VERSION.SDK_INT<31||!SpeechRecognizer.isOnDeviceRecognitionAvailable(this)){error="Cihazda Android yerel ASR yok; çevrimiçi servise geçilmedi.";render();return;}if(sr!=null)sr.destroy();final int generation=++recognitionGeneration;stopPlayback();if(tts!=null)tts.stop();try{sr=SpeechRecognizer.createOnDeviceSpeechRecognizer(this);listening=true;error="";recognizeAt=SystemClock.elapsedRealtime();asr=null;
  sr.setRecognitionListener(new RecognitionListener(){
   public void onReadyForSpeech(Bundle p){}public void onBeginningOfSpeech(){}public void onRmsChanged(float r){}public void onBufferReceived(byte[] b){}public void onEndOfSpeech(){}
   public void onError(int e){if(generation!=recognitionGeneration||destroyed)return;listening=false;error="Yerel ASR hata kodu "+e;render();}
   public void onPartialResults(Bundle b){if(generation!=recognitionGeneration||destroyed)return;ArrayList<String> x=b.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);if(x!=null&&!x.isEmpty())conversation.setText("Geçici: "+x.get(0));}
   public void onResults(Bundle b){if(generation!=recognitionGeneration||destroyed)return;listening=false;ArrayList<String> x=b.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);lastTranscript=x==null||x.isEmpty()?"":x.get(0);
    try{asr=new JSONObject().put("provider","Android on-device SpeechRecognizer").put("transcript",lastTranscript).put("elapsed_ms",SystemClock.elapsedRealtime()-recognizeAt).put("locale",locale().toLanguageTag()).put("same_audio_as_phoneme_analysis",false).put("grammar_correction","unavailable");}catch(JSONException ignored){}
    conversation.setText("Transkript: "+lastTranscript+"\nGeçen süre: "+(SystemClock.elapsedRealtime()-recognizeAt)+" ms (konuşma süresi dahil)\nDil bilgisi düzeltmesi: model aktarılmadı.");render();}
   public void onEvent(int e,Bundle b){}
  });Intent i=new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH);i.putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL,RecognizerIntent.LANGUAGE_MODEL_FREE_FORM);i.putExtra(RecognizerIntent.EXTRA_LANGUAGE,locale().toLanguageTag());i.putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS,true);i.putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE,true);sr.startListening(i);render();
 }catch(Exception e){listening=false;error="Yerel ASR açılamadı: "+e.getMessage();render();}}
 void open(int request,String type){Intent i=new Intent(Intent.ACTION_OPEN_DOCUMENT).setType(type).addCategory(Intent.CATEGORY_OPENABLE);startActivityForResult(i,request);}
 void create(String name,String mime,byte[] bytes){pendingBytes=bytes;pendingName=name;pendingMime=mime;Intent i=new Intent(Intent.ACTION_CREATE_DOCUMENT).setType(mime).addCategory(Intent.CATEGORY_OPENABLE).putExtra(Intent.EXTRA_TITLE,name);startActivityForResult(i,EXPORT);}
 @Override protected void onActivityResult(int request,int result,Intent data){super.onActivityResult(request,result,data);if(result!=RESULT_OK||data==null||data.getData()==null){if(request==EXPORT)pendingBytes=null;render();return;}Uri uri=data.getData();if(request==WAV){task("WAV okunuyor",()->{try(InputStream in=getContentResolver().openInputStream(uri)){if(in==null)throw new IOException("WAV açılamadı");short[] p=AudioData.readWav(in);pcm=p;phoneme=null;comparison=null;turnResult=null;vadResult=null;qualityResult=null;stressResult=null;moonResult=null;languageResult=null;grammarResult=null;recordOrigin="WAV dosyası";}return null;});}else if(request==GRAMMAR_PACK){grammarResult=null;task("Özel GrammarLab ZIP ve cihaz çıkarımı doğrulanıyor",()->{lenaEngine.close();moonEngine.close();try(InputStream in=getContentResolver().openInputStream(uri)){if(in==null)throw new IOException("ZIP açılamadı");grammarEngine.install(in);}return null;});}else if(request==MODEL||request==MODEL_B||request==MODEL_C){task("Model ZIP doğrulanıyor",()->{try(InputStream in=getContentResolver().openInputStream(uri)){if(in==null)throw new IOException("ZIP açılamadı");(request==MODEL?engine:request==MODEL_B?engineB:engineC).install(in);}phoneme=null;comparison=null;return null;});}else if(request==EXPORT&&pendingBytes!=null){byte[] b=pendingBytes;pendingBytes=null;task("Rapor kaydediliyor",()->{try(OutputStream out=getContentResolver().openOutputStream(uri,"w")){if(out==null)throw new IOException("Dosya açılamadı");out.write(b);}return null;});}}
 void exportReport(){try{JSONObject r=new JSONObject().put("schema",1).put("research_only",true).put("release_approved",false).put("time_ms",System.currentTimeMillis()).put("prompt",utterance.getText().toString()).put("mode",mode).put("error",error).put("phoneme",phoneme==null?JSONObject.NULL:phoneme).put("conversation",asr==null?JSONObject.NULL:asr).put("same_record_comparison",comparison==null?JSONObject.NULL:comparison).put("smart_turn",turnResult==null?JSONObject.NULL:turnResult).put("silero_vad",vadResult==null?JSONObject.NULL:vadResult).put("dnsmos",qualityResult==null?JSONObject.NULL:qualityResult).put("lena_voice",lenaVoiceResult==null?JSONObject.NULL:lenaVoiceResult).put("stress_mobile",stressResult==null?JSONObject.NULL:stressResult).put("moonshine_same_record",moonResult==null?JSONObject.NULL:moonResult).put("v7_language_mobile",languageResult==null?JSONObject.NULL:languageResult).put("grammar_private",grammarResult==null?JSONObject.NULL:grammarResult).put("unavailable",new JSONArray(Arrays.asList("trained DecisionLab specialists/fusion/calibration","StressLab full original research pipeline","Team2 full V7","validated grammar correction and teacher intent routing","production Lena voice approval")));
  if(pcm!=null)r.put("audio",new JSONObject().put("source",recordOrigin).put("samples",pcm.length).put("duration_s",pcm.length/16000.).put("rms",AudioData.rms(pcm)).put("clipped_fraction",AudioData.clipped(pcm)));
  int f=format.getSelectedItemPosition();String result,ext,mime;
  if(f==0){result=r.toString(2);ext="json";mime="application/json";}
  else if(f==1){StringBuilder csv=new StringBuilder("phone,frame_start,frame_end_exclusive,uncalibrated_posterior,model_sha256\n");if(phoneme!=null){JSONArray arr=phoneme.getJSONArray("tokens");for(int i=0;i<arr.length();i++){JSONObject t=arr.getJSONObject(i);csv.append('"').append(t.getString("phone").replace("\"","\"\"")).append('"').append(',').append(t.getInt("frame_start")).append(',').append(t.getInt("frame_end_exclusive")).append(',').append(t.getDouble("mean_uncalibrated_posterior")).append(',').append(phoneme.getString("sha256")).append('\n');}}result=csv.toString();ext="csv";mime="text/csv";}
  else{result="SpeechLab & Lena / ARAŞTIRMA\nKesin teşhis değildir.\n\n"+signal.getText()+"\n\n"+phones.getText()+"\n\n"+conversation.getText()+"\n\n"+comparisons.getText()+"\n\n"+turnView.getText()+"\n\n"+vadView.getText()+"\n\n"+qualityView.getText()+"\n\n"+moonView.getText()+"\n\n"+languageView.getText()+"\n\n"+grammarView.getText()+"\n\n"+stressView.getText()+"\n\n"+lenaVoiceView.getText()+"\n\n"+models.getText();ext="txt";mime="text/plain";}
  create("speechlab-report-"+System.currentTimeMillis()+"."+ext,mime,result.getBytes(StandardCharsets.UTF_8));
 }catch(Exception e){error="Rapor: "+e.getMessage();render();}}
 @Override protected void onStop(){super.onStop();voiceGeneration++;recording.set(false);stopPlayback();if(tts!=null)tts.stop();if(sr!=null&&listening){recognitionGeneration++;sr.cancel();listening=false;}}
 @Override protected void onDestroy(){destroyed=true;recording.set(false);stopPlayback();if(sr!=null)sr.destroy();if(tts!=null)tts.shutdown();voiceGeneration++;try{worker.execute(()->{lenaEngine.close();moonEngine.close();});}catch(RejectedExecutionException ignored){}worker.shutdown();super.onDestroy();}
}
