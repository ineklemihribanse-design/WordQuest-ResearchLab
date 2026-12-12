package wordquest.speech.acousticlab;
/** Conservative technical recording checks, not a pronunciation detector. */
public final class RecordingGate {
    private RecordingGate(){}
    public enum State{OK,TOO_SHORT,QUIET,CLIPPED,NO_DYNAMIC_SIGNAL}
    public static final class Result{
        public final State state;public final double rmsDb,clippedFraction,activeSeconds;
        Result(State s,double db,double c,double sec){state=s;rmsDb=db;clippedFraction=c;activeSeconds=sec;}
    }
    public static Result inspect(short[] pcm,int sr){
        if(pcm==null||sr!=16000)throw new IllegalArgumentException("Invalid recording");
        if(pcm.length<sr/4)return new Result(State.TOO_SHORT,-120,0,0);
        double sum=0,energy=0;int clipped=0;
        for(short x:pcm){double v=x/32768.0;sum+=v;energy+=v*v;if(Math.abs((int)x)>=32700)clipped++;}
        double rms=Math.sqrt(energy/pcm.length),db=20*Math.log10(Math.max(1e-6,rms)),clip=clipped/(double)pcm.length;
        double variance=Math.max(0,energy/pcm.length-Math.pow(sum/pcm.length,2));
        int window=sr/50,active=0;
        for(int start=0;start+window<=pcm.length;start+=window){
            double m=0,e=0;for(int i=start;i<start+window;i++){double v=pcm[i]/32768.0;m+=v;e+=v*v;}
            if(e/window-Math.pow(m/window,2)>=1e-6)active++;
        }
        double seconds=active*window/(double)sr;
        State state=clip>.10?State.CLIPPED:rms<.001?State.QUIET:variance<1e-9||seconds<.10?State.NO_DYNAMIC_SIGNAL:State.OK;
        return new Result(state,db,clip,seconds);
    }
}
