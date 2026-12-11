package research.lena;
import java.util.List;
import java.util.Objects;

/** Single serialized boundary for the existing coordinator and playback gate.
 * All model callbacks must enter through this boundary; no direct device access.
 * This JVM reference has no Android microphone, hardware clock or actual model adapter.
 */
public final class LiveRuntime {
    private final VoiceCoordinator coordinator=new VoiceCoordinator();
    private final PlaybackGate playback;
    private VoiceCoordinator.AudioPermit issued;
    private boolean failed;
    public LiveRuntime(PlaybackGate.Sink sink){playback=new PlaybackGate(sink);}
    private void fail(){failed=true;issued=null;coordinator.close();playback.cancel();}
    public synchronized boolean open(long session){
        if(failed||!coordinator.open(session))return false;
        issued=null;if(!playback.reset(coordinator.ticket())){fail();return false;}return true;
    }
    public synchronized VoiceCoordinator.Action speech(long session,boolean confirmed,boolean uncertain){
        if(failed)return null;
        var before=coordinator.ticket();var action=coordinator.speech(session,confirmed,uncertain);
        if(action!=null&&!before.equals(action.ticket())){
            issued=null;
            if(!playback.reset(action.ticket())){fail();return null;}
        }
        return action;
    }
    public synchronized boolean pause(VoiceCoordinator.Ticket t){return !failed&&coordinator.pause(t);}
    public synchronized boolean endpoint(VoiceCoordinator.Ticket t,boolean confirmed){return !failed&&coordinator.endpoint(t,confirmed);}
    public synchronized boolean transcript(VoiceCoordinator.Ticket t,String text,boolean finalText){return !failed&&coordinator.finalTranscript(t,text,finalText);}
    public synchronized boolean sentence(VoiceCoordinator.Ticket t,String text,boolean correction){return !failed&&coordinator.sentence(t,text,correction);}
    public synchronized List<VoiceCoordinator.Exchange> context(VoiceCoordinator.Ticket t){return failed?List.of():coordinator.context(t);}
    public synchronized VoiceCoordinator.AudioPermit take(VoiceCoordinator.Ticket t){
        if(failed||issued!=null)return null;
        issued=coordinator.take(t);return issued;
    }
    private boolean current(VoiceCoordinator.AudioPermit p){
        return !failed&&p!=null&&Objects.equals(issued,p)&&coordinator.ticket().equals(p.ticket());
    }
    public synchronized boolean begin(VoiceCoordinator.AudioPermit p,int samples){
        if(!current(p))return false;
        boolean ok=playback.begin(p,samples);if(playback.faulted())fail();return ok;
    }
    public synchronized boolean packet(VoiceCoordinator.AudioPermit p,int offset,short[] pcm){
        if(!current(p))return false;
        boolean ok=playback.packet(p,offset,pcm);if(playback.faulted())fail();return ok;
    }
    /** Real adapter must supply measured played samples for this sentence, not queued bytes. */
    public synchronized boolean acknowledge(VoiceCoordinator.AudioPermit p,int played){
        if(!current(p))return false;
        var ack=playback.acknowledge(p,played);if(ack==null)return false;
        issued=null;
        if(!coordinator.played(ack)){fail();return false;}return true;
    }
    public synchronized boolean seal(VoiceCoordinator.Ticket t){return !failed&&coordinator.seal(t);}
    public synchronized void close(){issued=null;coordinator.close();if(!playback.cancel())failed=true;}
    public synchronized boolean failed(){return failed;}
}
