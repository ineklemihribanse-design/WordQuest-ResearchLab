package wordquest.speech.acousticlab;
import com.k2fsa.sherpa.onnx.*;
import java.io.File;
import java.io.IOException;
import java.util.function.BooleanSupplier;

/** Local utterance transcription, not a pronunciation score. */
public final class NativeWhisperEngine {
    private NativeWhisperEngine(){}
    public static String recognize(File root,short[] pcm,BooleanSupplier stop)throws Exception{
        if(pcm==null||pcm.length>320000||RecordingGate.inspect(pcm,16000).state!=RecordingGate.State.OK)throw new IOException("Kayıt kalite kontrolünden geçmedi");
        WhisperAssets.verify(root,stop);
        if(stop.getAsBoolean())throw new IOException("Durduruldu");
        OfflineWhisperModelConfig w=new OfflineWhisperModelConfig();w.setEncoder(new File(root,WhisperAssets.ENCODER).getAbsolutePath());w.setDecoder(new File(root,WhisperAssets.DECODER).getAbsolutePath());w.setLanguage("en");w.setTask("transcribe");
        OfflineModelConfig m=new OfflineModelConfig();m.setWhisper(w);m.setTokens(new File(root,WhisperAssets.TOKENS).getAbsolutePath());m.setNumThreads(2);m.setProvider("cpu");m.setDebug(false);
        OfflineRecognizerConfig c=new OfflineRecognizerConfig();c.setModelConfig(m);c.setDecodingMethod("greedy_search");
        FeatureConfig f=new FeatureConfig();f.setSampleRate(16000);f.setFeatureDim(80);c.setFeatConfig(f);
        OfflineRecognizer engine=new OfflineRecognizer(null,c);
        try{
            OfflineStream stream=engine.createStream();
            try{
                float[] samples=new float[pcm.length];for(int i=0;i<pcm.length;i++)samples[i]=pcm[i]/32768f;
                stream.acceptWaveform(samples,16000);engine.decode(stream);
                if(stop.getAsBoolean())throw new IOException("Durduruldu");
                String result=engine.getResult(stream).getText();
                if(result==null||result.trim().isEmpty())throw new IOException("Konuşma tanınamadı");
                return result.trim();
            }finally{stream.release();}
        }finally{engine.release();}
    }
}
