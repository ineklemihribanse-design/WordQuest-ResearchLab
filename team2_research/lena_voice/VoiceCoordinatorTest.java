package research.lena;
import java.util.List;
import java.util.Random;
import static research.lena.VoiceCoordinator.Phase.*;

public final class VoiceCoordinatorTest {
    private static int passed;
    static void check(boolean b){if(!b)throw new AssertionError();}
    static VoiceCoordinator fresh(){var v=new VoiceCoordinator();check(v.open(1));return v;}
    static VoiceCoordinator.Ticket think(VoiceCoordinator v,String text){
        var t=v.speech(1,true,false).ticket();
        check(v.pause(t));check(v.endpoint(t,true));check(v.finalTranscript(t,text,true));return t;
    }
    static void finish(VoiceCoordinator v,VoiceCoordinator.Ticket t,String reply){
        check(v.sentence(t,reply,false));var a=v.take(t);check(a!=null);check(v.seal(t));check(v.played(a));check(v.phase()==WAIT);
    }
    static void test(String label,Runnable f){f.run();passed++;System.out.println("PASS "+label);}
    public static void main(String[] args){
        test("pause_is_not_endpoint",()->{var v=fresh();var t=v.speech(1,true,false).ticket();check(v.pause(t));check(!v.endpoint(t,false));check(!v.finalTranscript(t,"unfinished",true));check(v.phase()==PAUSE);});
        test("resume_same_turn_invalidates_generation",()->{var v=fresh();var t=v.speech(1,true,false).ticket();check(v.pause(t));var a=v.speech(1,true,false);check(a.cancelGeneration()&&!a.flushPlayback());check(a.ticket().turn()==t.turn());check(!a.ticket().equals(t));check(!v.endpoint(t,true));});
        test("partial_transcript_rejected",()->{var v=fresh();var t=v.speech(1,true,false).ticket();check(v.pause(t));check(v.endpoint(t,true));check(!v.finalTranscript(t,"partial",false));check(!v.sentence(t,"Hello.",false));});
        test("final_transcript_immutable",()->{var v=fresh();var t=think(v,"first");check(!v.finalTranscript(t,"late",true));check(v.learnerText(t).equals("first"));});
        test("only_complete_neutral_sentences",()->{var v=fresh();var t=think(v,"hello");check(!v.sentence(t,"Incomplete",false));check(!v.sentence(t,"You are wrong.",true));check(v.sentence(t,"Tell me more.",false));});
        test("bounded_queue_and_order",()->{var v=fresh();var t=think(v,"hello");check(v.sentence(t,"First.",false));check(v.sentence(t,"Second.",false));check(!v.sentence(t,"Third.",false));var a=v.take(t);check(v.take(t)==null);check(!v.played(new VoiceCoordinator.AudioPermit(t,1,"Second.")));check(v.played(a));check(!v.played(a));check(v.sentence(t,"Third.",false));check(v.seal(t));check(!v.sentence(t,"Fourth.",false));check(v.played(v.take(t)));check(v.played(v.take(t)));check(v.phase()==WAIT);});
        test("echo_does_not_interrupt",()->{var v=fresh();var t=think(v,"hello");check(v.sentence(t,"Hello.",false));check(v.speech(1,true,true)==null);check(v.ticket().equals(t));check(v.phase()==SPEAK);});
        test("interrupt_flush_and_reject_stale",()->{var v=fresh();var t=think(v,"hello");check(v.sentence(t,"First.",false));var p=v.take(t);var a=v.speech(1,true,false);check(a.flushPlayback()&&a.cancelGeneration());check(!v.played(p));check(!v.sentence(t,"Late.",false));check(v.phase()==LISTEN);});
        test("only_heard_reply_remembered",()->{var v=fresh();var t=think(v,"my name is Ada");check(v.sentence(t,"Hello Ada.",false));check(v.sentence(t,"An unheard sentence.",false));check(v.played(v.take(t)));var p=v.take(t);var a=v.speech(1,true,false);check(a.flushPlayback());check(!v.played(p));var n=a.ticket();check(v.pause(n));check(v.endpoint(n,true));check(v.finalTranscript(n,"What did you say?",true));check(v.context(n).equals(List.of(new VoiceCoordinator.Exchange("my name is Ada","Hello Ada."))));});
        test("zero_played_no_history",()->{var v=fresh();var t=think(v,"hello");check(v.sentence(t,"Hello.",false));var n=v.speech(1,true,false).ticket();check(v.pause(n));check(v.endpoint(n,true));check(v.finalTranscript(n,"again",true));check(v.context(n).isEmpty());});
        test("bounded_history",()->{var v=fresh();for(int i=0;i<10;i++)finish(v,think(v,"turn "+i),"Reply "+i+".");var t=think(v,"next");check(v.context(t).size()==8);check(v.context(t).get(0).learner().equals("turn 2"));});
        test("close_clears_memory_and_cancels",()->{var v=fresh();finish(v,think(v,"secret"),"Reply.");var t=think(v,"next");check(v.sentence(t,"Hello.",false));var p=v.take(t);check(v.close().flushPlayback());check(!v.played(p));check(!v.open(1));check(v.open(2));check(v.speech(1,true,false)==null);var n=v.speech(2,true,false).ticket();check(v.pause(n));check(v.endpoint(n,true));check(v.finalTranscript(n,"new session",true));check(v.context(n).isEmpty());});
        test("stale_callback_fuzz_10000",()->{var v=fresh();var rng=new Random(762);for(int i=0;i<10000;i++){var t=think(v,"hello");check(v.sentence(t,"First.",false));var p=v.take(t);var n=v.speech(1,true,false).ticket();check(!v.played(p));check(!v.sentence(t,"Stale.",false));check(!v.endpoint(t,true));check(v.pause(n));check(v.endpoint(n,true));check(v.finalTranscript(n,"new",true));if(rng.nextBoolean())finish(v,n,"Next.");else {check(v.sentence(n,"Next.",false));check(v.seal(n));check(v.played(v.take(n)));}}});
        System.out.println("{\"experiment\":\"lena_voice_coordinator\",\"tests_passed\":"+passed+",\"stale_trials\":10000,\"release_eligible\":false,\"scope\":\"JVM synthetic coordinator; no actual mic, audio playback or language model\"}");
    }
}
