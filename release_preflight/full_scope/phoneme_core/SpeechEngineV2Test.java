package wordquest.speech.acousticlab;
import java.util.*;
public final class SpeechEngineV2Test {
    private static void check(boolean ok,String s){if(!ok)throw new AssertionError(s);}
    private static float[][] logits(int... phones){
        float[][] out=new float[phones.length][5];for(int i=0;i<phones.length;i++){Arrays.fill(out[i],-8);out[i][phones[i]]=8;}return out;
    }
    private static final int[] ALPHABET={1,2,3,4};
    private static SpeechEngineV2.Analysis run(int[] ref,int... heard){return SpeechEngineV2.analyze(logits(heard),0,ALPHABET,new int[][]{ref},true);}
    private static SpeechEngineV2.Hypothesis find(SpeechEngineV2.Analysis a,int... seq){
        for(SpeechEngineV2.Hypothesis h:a.ranked)if(Arrays.equals(h.sequence,seq))return h;
        throw new AssertionError("candidate missing "+Arrays.toString(seq));
    }
    public static void main(String[] args){
        check(Arrays.equals(SpeechEngineV2.decode(logits(1,1,0,1,2,2,0),0),new int[]{1,1,2}),"independent repeated phones");
        SpeechEngineV2.Analysis a=run(new int[]{1,2,3},0,1,0,4,0,3,0);
        SpeechEngineV2.Hypothesis h=find(a,1,4,3);
        check(h.gain>0&&h.edits.get(0).kind==SpeechEngineV2.Kind.SUBSTITUTE,"substitution evidence");
        check(Arrays.equals(a.independentPhones,new int[]{1,4,3}),"not forced to reference");
        check(a.referenceSpans.length==3,"alignment");
        a=run(new int[]{1,2,3},0,1,0,0,0,3,0);
        check(find(a,1,3).gain>0,"deletion evidence");
        a=run(new int[]{1,3},0,1,0,2,0,3,0);
        check(find(a,1,2,3).gain>0,"insertion evidence");
        a=run(new int[]{1,1},0,1,0,0,0);
        check(find(a,1).ambiguous,"repeated phone deletion ambiguity");
        a=SpeechEngineV2.analyze(logits(0,1,0,4,0),0,ALPHABET,new int[][]{{1,2},{1,4}},true);
        check(a.referenceVariant==1,"valid dialect variant");
        for(SpeechEngineV2.Hypothesis q:a.ranked)check(!Arrays.equals(q.sequence,new int[]{1,2}),"allowed variant not error");
        a=SpeechEngineV2.analyze(logits(1,0),0,ALPHABET,new int[][]{{1}},false);
        check(a.status==SpeechEngineV2.Status.RETRY_AUDIO,"quality gate");
        check(SpeechDecisionV2.decide(a,null,null,"v2",SpeechDecisionV2.Accent.US,"tr",.99,true,true,false).verdict==SpeechDecisionV2.Verdict.RETRY,"retry");
        a=run(new int[]{1,2,3},0,1,0,4,0,3,0);h=find(a,1,4,3);
        check(SpeechDecisionV2.decide(a,h,null,"v2",SpeechDecisionV2.Accent.US,"tr",.99,true,true,false).verdict==SpeechDecisionV2.Verdict.INSUFFICIENT_EVIDENCE,"missing calibration");
        SpeechDecisionV2.Calibration c=new SpeechDecisionV2.Calibration("v2","synthetic-test-only",SpeechDecisionV2.Accent.US,"tr",SpeechEngineV2.Kind.SUBSTITUTE,.90,.95,.80,30,40);
        check(SpeechDecisionV2.decide(a,h,c,"v2",SpeechDecisionV2.Accent.US,"tr",.99,true,true,true).verdict==SpeechDecisionV2.Verdict.INSUFFICIENT_EVIDENCE,"conflict veto");
        check(SpeechDecisionV2.decide(a,h,c,"wrong-model",SpeechDecisionV2.Accent.US,"tr",.99,true,true,false).verdict==SpeechDecisionV2.Verdict.INSUFFICIENT_EVIDENCE,"version mismatch");
        check(SpeechDecisionV2.decide(a,h,c,"v2",SpeechDecisionV2.Accent.UK,"tr",.99,true,true,false).verdict==SpeechDecisionV2.Verdict.INSUFFICIENT_EVIDENCE,"accent mismatch");
        System.out.println("V2 synthetic core regression passed; no real-audio or calibration accuracy claim");
    }
}
