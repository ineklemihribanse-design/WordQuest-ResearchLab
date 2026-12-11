package research.lena;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicInteger;
public final class LiveRuntimeTest {
    static void check(boolean ok){if(!ok)throw new AssertionError();}
    static class Sink implements PlaybackGate.Sink {
        int queued;boolean full,broken;
        public boolean offer(short[] pcm){if(broken)throw new IllegalStateException();if(full)return false;queued+=pcm.length;return true;}
        public void stopAndFlush(){queued=0;}
    }
    static VoiceCoordinator.Ticket start(LiveRuntime r,long id){
        var a=r.speech(id,true,false);check(a!=null);var t=a.ticket();
        check(r.pause(t));check(r.endpoint(t,true));check(r.transcript(t,"Hello there.",true));return t;
    }
    public static void main(String[] args)throws Exception{
        Sink s=new Sink();LiveRuntime r=new LiveRuntime(s);check(r.open(1));
        var t=start(r,1);check(r.sentence(t,"Hello.",false));check(r.sentence(t,"How are you?",false));check(r.seal(t));
        var p=r.take(t);check(p!=null&&r.begin(p,960));
        s.full=true;check(!r.packet(p,0,new short[480]));s.full=false;
        check(r.packet(p,0,new short[480]));check(!r.acknowledge(p,480));
        check(r.packet(p,480,new short[480]));check(!r.acknowledge(p,959));check(r.acknowledge(p,960));
        var q=r.take(t);check(q!=null&&r.begin(q,480));check(r.packet(q,0,new short[480]));
        check(r.speech(1,true,true)==null);
        var b=r.speech(1,true,false);check(b!=null&&b.flushPlayback()&&s.queued==0);
        check(!r.acknowledge(q,480)&&!r.packet(q,0,new short[480]));
        var next=b.ticket();check(r.pause(next)&&r.endpoint(next,true)&&r.transcript(next,"Next.",true));
        var history=r.context(next);check(history.size()==1&&history.get(0).heardReply().equals("Hello."));
        r.close();
        AtomicInteger late=new AtomicInteger();
        for(int i=0;i<1000;i++){
            Sink fs=new Sink();LiveRuntime x=new LiveRuntime(fs);check(x.open(1));
            var old=start(x,1);check(x.sentence(old,"Hello.",false));var permit=x.take(old);check(x.begin(permit,480));
            CountDownLatch begin=new CountDownLatch(1),cancelled=new CountDownLatch(1);
            Thread writer=new Thread(()->{try{begin.await();x.packet(permit,0,new short[480]);cancelled.await();if(x.packet(permit,0,new short[480])||x.acknowledge(permit,480))late.incrementAndGet();}catch(InterruptedException e){late.incrementAndGet();}});
            writer.start();begin.countDown();check(x.speech(1,true,false)!=null);cancelled.countDown();writer.join();
            check(fs.queued==0);check(!x.begin(permit,480));x.close();
        }
        check(late.get()==0);
        Sink fs=new Sink();LiveRuntime x=new LiveRuntime(fs);check(x.open(1));var old=start(x,1);check(x.sentence(old,"Hello.",false));var permit=x.take(old);check(x.begin(permit,480));fs.broken=true;
        check(!x.packet(permit,0,new short[480])&&x.failed()&&x.speech(1,true,false)==null);
        System.out.println("{\"experiment\":\"lena_live_runtime\",\"race_trials\":1000,\"late_writes_or_acknowledgements\":0,\"heard_only_history\":true,\"failure_closed\":true,\"release_eligible\":false,\"scope\":\"JVM synthetic sink only, no physical latency or actual playback\"}");
    }
}
