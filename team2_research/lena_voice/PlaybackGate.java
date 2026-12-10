package research.lena;

import java.util.Arrays;
import java.util.Objects;

/** Portable playback gate; serializes nonblocking device writes against cancellation.
 * The adapter must never block in offer/flush and must accurately acknowledge heard
 * samples from the hardware playback head, not just bytes written. */
public final class PlaybackGate {
    public interface Sink {
        boolean offer(short[] pcm);
        void stopAndFlush();
    }
    private final Sink sink;
    private VoiceCoordinator.AudioPermit active;
    private VoiceCoordinator.Ticket ticket;
    private int nextIndex;
    private long generationFloor=-1;
    private int expected, written;
    private boolean faulted;
    private static final int MAX_PACKET=480; // 20 ms at 24 kHz
    public PlaybackGate(Sink sink){this.sink=Objects.requireNonNull(sink);}
    /** Trusted coordinator supplies its current ticket before starting a turn. */
    public synchronized boolean reset(VoiceCoordinator.Ticket next){
        if(next==null||faulted||next.generation()<=generationFloor)return false;
        if(!cancel())return false;
        ticket=next;generationFloor=next.generation();nextIndex=0;return true;
    }
    public synchronized boolean begin(VoiceCoordinator.AudioPermit permit,int totalSamples){
        if(faulted||active!=null||permit==null||!Objects.equals(ticket,permit.ticket())||permit.index()!=nextIndex||totalSamples<=0||totalSamples>24_000*60)return false;
        active=permit;expected=totalSamples;written=0;return true;
    }
    public synchronized boolean packet(VoiceCoordinator.AudioPermit permit,int offset,short[] pcm){
        if(faulted||active==null||!active.equals(permit)||offset!=written||pcm==null||pcm.length==0||pcm.length>MAX_PACKET||pcm.length>expected-written)return false;
        try{
            if(!sink.offer(Arrays.copyOf(pcm,pcm.length)))return false;
            written+=pcm.length;return true;
        }catch(RuntimeException e){faulted=true;active=null;try{sink.stopAndFlush();}catch(RuntimeException ignored){}return false;}
    }
    public synchronized VoiceCoordinator.AudioPermit acknowledge(VoiceCoordinator.AudioPermit permit,int playedSamples){
        if(faulted||active==null||!active.equals(permit)||written!=expected||playedSamples!=expected)return null;
        var result=active;active=null;written=expected=0;nextIndex++;return result;
    }
    /** Caller must invoke for every coordinator interruption, before starting new audio. */
    public synchronized boolean cancel(){
        active=null;written=expected=0;ticket=null;
        try{sink.stopAndFlush();return !faulted;}
        catch(RuntimeException e){faulted=true;return false;}
    }
    public synchronized boolean faulted(){return faulted;}
}
