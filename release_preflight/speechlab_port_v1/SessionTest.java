package wordquest.speech.acousticlab;
public final class SessionTest {
    static int n;
    static void check(boolean x){if(!x)throw new AssertionError("case "+n);n++;}
    static short[] wave(int len){short[] x=new short[len];for(int i=0;i<len;i++)x[i]=(short)(2000*Math.sin(i*.1));return x;}
    public static void main(String[] args){
        for(boolean fg:new boolean[]{false,true})for(boolean perm:new boolean[]{false,true}){
            SpeechLabSession s=new SpeechLabSession();long t=s.start(fg,perm);check((t>0)==(fg&&perm));check(s.playback(t)==null);
        }
        for(boolean finish:new boolean[]{false,true})for(boolean cancel:new boolean[]{false,true})for(boolean fg:new boolean[]{false,true})for(boolean failed:new boolean[]{false,true})for(int rate:new int[]{8000,16000})for(int len:new int[]{0,3999,4000,128000,128001}){
            SpeechLabSession s=new SpeechLabSession();long t=s.start(true,true);check(t>0);check(s.start(true,true)==0);
            if(finish)check(s.finish(t));if(cancel)s.cancel();
            short[] x=wave(len);boolean expected=!cancel&&fg&&!failed&&rate==16000&&len>=4000&&len<=128000&&(finish||len==128000);
            check(s.complete(t,x,rate,fg,failed)==expected);check((s.playback(t)!=null)==expected);check(!s.complete(t,x,rate,fg,failed));
            if(expected){short[] a=s.playback(t);a[0]=123;check(s.playback(t)[0]!=123);}
            s.cancel();check(s.playback(t)==null);long u=s.start(true,true);check(u!=t);check(!s.finish(t));check(!s.complete(t,x,rate,true,false));check(s.status()==SpeechLabSession.Status.RECORDING);
        }
        for(short v:new short[]{0,1200,32767}){SpeechLabSession s=new SpeechLabSession();long t=s.start(true,true);s.finish(t);short[] x=new short[16000];java.util.Arrays.fill(x,v);check(!s.complete(t,x,16000,true,false));check(s.status()==SpeechLabSession.Status.RETRY);}
        System.out.println("SESSION_TEST_PASS="+n);
    }
}
