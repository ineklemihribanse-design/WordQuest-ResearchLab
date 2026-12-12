package wordquest.speech.acousticlab;

import java.util.Arrays;

/** Model-free session policy. The Android host owns permission, AudioRecord and playback. */
public final class SpeechLabSession {
    public static final int RATE=16000, MAX_SAMPLES=RATE*8;
    public enum Status { IDLE, RECORDING, FINISHING, READY, PERMISSION_DENIED, RETRY, CANCELLED }
    private long generation;
    private Status state=Status.IDLE;
    private short[] pcm;
    public synchronized long start(boolean foreground, boolean permission) {
        if(state==Status.RECORDING||state==Status.FINISHING)return 0;
        invalidate();
        if(!foreground){state=Status.CANCELLED;return 0;}
        if(!permission){state=Status.PERMISSION_DENIED;return 0;}
        state=Status.RECORDING;return generation;
    }
    public synchronized boolean finish(long token){
        if(token!=generation||state!=Status.RECORDING)return false;
        state=Status.FINISHING;return true;
    }
    public synchronized boolean complete(long token,short[] data,int rate,boolean foreground,boolean failed){
        if(token!=generation||!(state==Status.RECORDING||state==Status.FINISHING))return false;
        if(!foreground){cancel();return false;}
        boolean ended=state==Status.FINISHING||(data!=null&&data.length==MAX_SAMPLES);
        if(failed||!ended||rate!=RATE||data==null||data.length<RATE/4||data.length>MAX_SAMPLES){state=Status.RETRY;return false;}
        if(RecordingGate.inspect(data,rate).state!=RecordingGate.State.OK){state=Status.RETRY;return false;}
        pcm=data.clone();state=Status.READY;return true;
    }
    public synchronized void cancel(){invalidate();state=Status.CANCELLED;}
    private void invalidate(){generation++;if(pcm!=null){Arrays.fill(pcm,(short)0);pcm=null;}}
    public synchronized Status status(){return state;}
    public synchronized short[] playback(long token){return token==generation&&state==Status.READY&&pcm!=null?pcm.clone():null;}
    public synchronized String feedback(){
        switch(state){
            case READY:return "Kayıt hazır. Dinleyebilir ve tekrar deneyebilirsin. Telaffuz hatası doğrulanmadı.";
            case PERMISSION_DENIED:return "Mikrofon izni gerekli. İstersen yazılı alıştırmaya devam et.";
            case RETRY:return "Kayıt teknik olarak değerlendirilemedi. Yeniden dene.";
            case CANCELLED:return "Kayıt iptal edildi.";
            default:return "Henüz değerlendirilebilir kayıt yok.";
        }
    }
}
