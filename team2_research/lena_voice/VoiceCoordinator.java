package research.lena;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/** Portable JVM reference coordinator. A device adapter must stop/flush actual audio
 * synchronously on interruption and acknowledge only samples actually played.
 * No model calls, Android microphone, production deployment or grammar diagnosis. */
public final class VoiceCoordinator {
    public enum Phase { CLOSED, WAIT, LISTEN, PAUSE, THINK, SPEAK }
    public record Ticket(long session, long turn, long generation) {}
    public record Exchange(String learner, String heardReply) {}
    public record Action(Ticket ticket, boolean cancelGeneration, boolean flushPlayback) {}
    public record AudioPermit(Ticket ticket, int index, String text) {}
    private record Segment(int index, String text) {}
    private static final int MAX_TURNS=8, MAX_TEXT=1200, MAX_SEGMENTS=16, MAX_SEGMENT=240;
    private long session, turn, generation;
    private Phase phase=Phase.CLOSED;
    private String transcript, heard="";
    private int nextIndex, playedIndex;
    private boolean sealed, inFlight;
    private final ArrayDeque<Segment> queue=new ArrayDeque<>();
    private final ArrayDeque<Exchange> history=new ArrayDeque<>();
    public synchronized Phase phase(){return phase;}
    public synchronized Ticket ticket(){return new Ticket(session,turn,generation);}
    private boolean current(Ticket t){return Objects.equals(t,ticket());}
    private void commitHeard(){
        if(transcript!=null && !heard.isBlank()){
            history.addLast(new Exchange(transcript,heard));
            while(history.size()>MAX_TURNS)history.removeFirst();
        }
    }
    private void invalidate(){
        generation++;queue.clear();transcript=null;heard="";nextIndex=0;playedIndex=0;sealed=false;inFlight=false;
    }
    public synchronized boolean open(long id){
        if(id<=session)return false;
        invalidate();history.clear();session=id;turn=0;phase=Phase.WAIT;return true;
    }
    /** confirmedNearEnd comes from VAD/double-talk evidence, not raw amplitude.
     * unknown echo never authorizes cancellation. */
    public synchronized Action speech(long id,boolean confirmedNearEnd,boolean echoUncertain){
        if(id!=session||phase==Phase.CLOSED||!confirmedNearEnd||echoUncertain)return null;
        if(phase==Phase.LISTEN)return new Action(ticket(),false,false);
        boolean cancel=phase==Phase.PAUSE||phase==Phase.THINK||phase==Phase.SPEAK;
        boolean flush=phase==Phase.SPEAK;
        boolean resume=phase==Phase.PAUSE||phase==Phase.THINK;
        if(flush)commitHeard();
        invalidate();if(!resume)turn++;
        phase=Phase.LISTEN;return new Action(ticket(),cancel,flush);
    }
    public synchronized boolean pause(Ticket t){
        if(!current(t)||phase!=Phase.LISTEN)return false;
        phase=Phase.PAUSE;return true;
    }
    public synchronized boolean endpoint(Ticket t,boolean confirmed){
        if(!current(t)||phase!=Phase.PAUSE||!confirmed)return false;
        phase=Phase.THINK;return true;
    }
    public synchronized boolean finalTranscript(Ticket t,String text,boolean isFinal){
        if(!current(t)||phase!=Phase.THINK||transcript!=null||!isFinal||text==null||text.isBlank()||text.length()>MAX_TEXT)return false;
        transcript=text.strip();return true;
    }
    /** Only finalized text plus bounded history of acknowledged spoken sentences. */
    public synchronized List<Exchange> context(Ticket t){
        if(!current(t)||transcript==null||(phase!=Phase.THINK&&phase!=Phase.SPEAK))return List.of();
        return List.copyOf(history);
    }
    public synchronized String learnerText(Ticket t){
        return current(t)&&(phase==Phase.THINK||phase==Phase.SPEAK)?transcript:null;
    }
    /** Submit complete speakable sentences, not partial token fragments.
     * Only neutral conversational replies in this prototype; correction routing is disabled. */
    public synchronized boolean sentence(Ticket t,String text,boolean correction){
        if(!current(t)||(phase!=Phase.THINK&&phase!=Phase.SPEAK)||transcript==null||sealed||correction||text==null||text.isBlank()||text.length()>MAX_SEGMENT||nextIndex>=MAX_SEGMENTS||queue.size()>=2)return false;
        String clean=text.strip();
        if(!clean.matches("(?s).*[.!?]$"))return false;
        queue.addLast(new Segment(nextIndex++,clean));phase=Phase.SPEAK;return true;
    }
    public synchronized AudioPermit take(Ticket t){
        if(!current(t)||phase!=Phase.SPEAK||inFlight||queue.isEmpty())return null;
        Segment s=queue.peekFirst();inFlight=true;return new AudioPermit(t,s.index(),s.text());
    }
    /** Device must verify complete audio playback, not just queued/written audio. */
    public synchronized boolean played(AudioPermit permit){
        if(permit==null||!current(permit.ticket())||phase!=Phase.SPEAK||!inFlight||queue.isEmpty())return false;
        Segment s=queue.peekFirst();
        if(permit.index()!=playedIndex||permit.index()!=s.index()||!s.text().equals(permit.text()))return false;
        queue.removeFirst();inFlight=false;playedIndex++;heard+=(heard.isEmpty()?"":" ")+s.text();finishIfReady();return true;
    }
    public synchronized boolean seal(Ticket t){
        if(!current(t)||phase!=Phase.SPEAK||sealed)return false;
        sealed=true;finishIfReady();return true;
    }
    private void finishIfReady(){
        if(sealed&&queue.isEmpty()&&!inFlight){commitHeard();invalidate();phase=Phase.WAIT;}
    }
    public synchronized Action close(){
        boolean flush=phase==Phase.SPEAK;invalidate();history.clear();phase=Phase.CLOSED;return new Action(ticket(),true,flush);
    }
}
