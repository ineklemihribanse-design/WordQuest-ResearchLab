package research.lena;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicInteger;
public final class PlaybackGateTest {
    static void check(boolean ok){if(!ok)throw new AssertionError();}
    static class Fake implements PlaybackGate.Sink {
        int samples,flushes;boolean full,broken;
        public boolean offer(short[] p){if(broken)throw new IllegalStateException();if(full)return false;samples+=p.length;return true;}
        public void stopAndFlush(){samples=0;flushes++;}
    }
    static VoiceCoordinator.AudioPermit permit(long generation,int index){return new VoiceCoordinator.AudioPermit(new VoiceCoordinator.Ticket(1,1,generation),index,"Hello.");}
    public static void main(String[] args)throws Exception{
        Fake f=new Fake();PlaybackGate g=new PlaybackGate(f);var p=permit(1,0);
        check(g.reset(p.ticket()));check(g.begin(p,960));
        check(!g.packet(p,480,new short[480]));check(!g.packet(p,0,new short[481]));
        f.full=true;check(!g.packet(p,0,new short[480]));f.full=false;
        check(g.packet(p,0,new short[480]));check(g.acknowledge(p,480)==null);
        check(g.packet(p,480,new short[480]));check(g.acknowledge(p,959)==null);
        check(g.acknowledge(p,960).equals(p));check(!g.begin(p,480));
        var p2=permit(1,1);check(g.begin(p2,480));check(g.cancel());check(f.samples==0);
        check(!g.packet(p2,0,new short[480]));check(!g.begin(p2,480));check(!g.reset(p.ticket()));
        System.out.println("PASS ordered packet writes, backpressure, heard acknowledgement and generation invalidation");
        AtomicInteger late=new AtomicInteger();
        for(int i=2;i<=1001;i++){
            var old=permit(i,0);check(g.reset(old.ticket()));check(g.begin(old,480));
            CountDownLatch start=new CountDownLatch(1),cancelled=new CountDownLatch(1);
            Thread writer=new Thread(()->{try{start.await();g.packet(old,0,new short[480]);cancelled.await();if(g.packet(old,0,new short[480])||g.begin(old,480))late.incrementAndGet();}catch(InterruptedException e){throw new RuntimeException(e);}});
            writer.start();start.countDown();check(g.cancel());cancelled.countDown();writer.join();
            check(f.samples==0);check(g.acknowledge(old,480)==null);
        }
        check(late.get()==0);
        System.out.println("PASS 1000 concurrent cancel/write races with zero post-cancel stale writes");
        var last=permit(1002,0);check(g.reset(last.ticket()));check(g.begin(last,480));f.broken=true;
        check(!g.packet(last,0,new short[480]));check(g.faulted());check(!g.reset(permit(1003,0).ticket()));
        System.out.println("PASS sink exception fails closed");
        System.out.println("{\"experiment\":\"lena_playback_gate\",\"race_trials\":1000,\"late_writes\":0,\"release_eligible\":false,\"scope\":\"synthetic sink, no device flush or microphone timing\"}");
    }
}
