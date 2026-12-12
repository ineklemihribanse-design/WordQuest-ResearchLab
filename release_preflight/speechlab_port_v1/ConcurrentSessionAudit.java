package wordquest.speech.acousticlab;
import java.util.concurrent.*;
public final class ConcurrentSessionAudit {
    static int checks;
    static void check(boolean b){if(!b)throw new AssertionError("check "+checks);checks++;}
    static final short[] WAVE=new short[8000];
    static {for(int i=0;i<WAVE.length;i++)WAVE[i]=(short)(3000*Math.sin(i*.1));}
    static <A,B> Object[] race(ExecutorService pool, Callable<A> a, Callable<B> b) throws Exception {
        CountDownLatch ready=new CountDownLatch(2), go=new CountDownLatch(1);
        Future<A> fa=pool.submit(()->{ready.countDown();go.await();return a.call();});
        Future<B> fb=pool.submit(()->{ready.countDown();go.await();return b.call();});
        if(!ready.await(5,TimeUnit.SECONDS))throw new AssertionError("workers not ready");
        go.countDown();return new Object[]{fa.get(5,TimeUnit.SECONDS),fb.get(5,TimeUnit.SECONDS)};
    }
    public static void main(String[] args)throws Exception {
        ExecutorService pool=Executors.newFixedThreadPool(2);
        int cancelFirstOrLast=0, completeBeforeCancel=0;
        try {
            for(int i=0;i<1000;i++){
                SpeechLabSession s=new SpeechLabSession();
                Object[] started=race(pool,()->s.start(true,true),()->s.start(true,true));
                long a=(long)started[0], b=(long)started[1], token=Math.max(a,b);
                check((a==0) != (b==0));check(token>0);check(s.finish(token));
                Object[] ended=race(pool,()->s.complete(token,WAVE,16000,true,false),()->{s.cancel();return true;});
                if((boolean)ended[0])completeBeforeCancel++;else cancelFirstOrLast++;
                check(s.status()==SpeechLabSession.Status.CANCELLED);check(s.playback(token)==null);
                long next=s.start(true,true);check(next>token);check(!s.complete(token,WAVE,16000,true,false));check(s.status()==SpeechLabSession.Status.RECORDING);check(s.finish(next));
                Object[] duplicate=race(pool,()->s.complete(next,WAVE,16000,true,false),()->s.complete(next,WAVE,16000,true,false));
                check((boolean)duplicate[0]!=(boolean)duplicate[1]);check(s.status()==SpeechLabSession.Status.READY);
                short[] copy=s.playback(next);check(copy!=null);copy[1]=Short.MAX_VALUE;check(s.playback(next)[1]==WAVE[1]);
                race(pool,()->s.playback(next),()->{s.cancel();return true;});
                check(s.playback(next)==null);check(s.status()==SpeechLabSession.Status.CANCELLED);
            }
            System.out.println("iterations=1000");System.out.println("complete_before_cancel="+completeBeforeCancel);System.out.println("complete_rejected="+cancelFirstOrLast);System.out.println("CONCURRENT_SESSION_PASS="+checks);
        }finally{pool.shutdownNow();}
    }
}
