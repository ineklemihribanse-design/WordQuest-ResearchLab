package wordquest.speech.acousticlab;
import java.util.*;

/** Policy for a future calibrated runtime. Does not calibrate or infer model
 * confidence. Missing/unsupported calibration always abstains. */
public final class SpeechDecisionV2 {
    private SpeechDecisionV2(){}
    public enum Accent { US, UK, UNKNOWN }
    public enum Verdict { CONFIRMED_ERROR, RETRY, INSUFFICIENT_EVIDENCE }
    public static final class Calibration {
        public final String modelVersion, corpusVersion;
        public final Accent referenceAccent;
        public final String learnerGroup;
        public final SpeechEngineV2.Kind kind;
        public final double threshold, validationPrecision, validationRecall;
        public final int heldoutSpeakers, verifiedErrors;
        public Calibration(String model,String corpus,Accent accent,String group,SpeechEngineV2.Kind kind,
                           double threshold,double precision,double recall,int speakers,int errors){
            this.modelVersion=model;corpusVersion=corpus;referenceAccent=accent;learnerGroup=group;this.kind=kind;
            this.threshold=threshold;validationPrecision=precision;validationRecall=recall;
            heldoutSpeakers=speakers;verifiedErrors=errors;
        }
        public boolean meetsResearchGate(){
            return modelVersion!=null&&!modelVersion.isEmpty()&&corpusVersion!=null&&!corpusVersion.isEmpty()
                && referenceAccent!=null&&referenceAccent!=Accent.UNKNOWN&&learnerGroup!=null&&!learnerGroup.isEmpty()&&kind!=null
                && probability(threshold)&&probability(validationPrecision)&&probability(validationRecall)
                && validationPrecision>=.90&&validationRecall>=.75&&heldoutSpeakers>=20&&verifiedErrors>=30;
        }
    }
    public static final class Decision {
        public final Verdict verdict;public final String feedback;
        Decision(Verdict v,String f){verdict=v;feedback=f;}
    }
    private static boolean probability(double x){return Double.isFinite(x)&&x>=0&&x<=1;}
    /** External confidence must be produced by the matching validated model.
     * Both independent and context evidence must support the edit; otherwise
     * abstain. No default thresholds or synthetic-data certification. */
    public static Decision decide(SpeechEngineV2.Analysis evidence,SpeechEngineV2.Hypothesis h,
                                  Calibration c,String modelVersion,Accent accent,String group,
                                  double calibratedProbability,boolean independentSupport,
                                  boolean contextSupport,boolean conflictingEvidence){
        if(evidence==null||evidence.status==SpeechEngineV2.Status.RETRY_AUDIO)
            return new Decision(Verdict.RETRY,"Daha net bir kayıt alalım.");
        if(evidence.status!=SpeechEngineV2.Status.EVIDENCE_ONLY||h==null||!evidence.ranked.contains(h)
                ||h.ambiguous||h.edits.size()!=1||!Double.isFinite(h.gain)||h.gain<=0
                ||c==null||!c.meetsResearchGate()||!Objects.equals(c.modelVersion,modelVersion)
                ||c.referenceAccent!=accent||!Objects.equals(c.learnerGroup,group)||c.kind!=h.edits.get(0).kind
                ||!probability(calibratedProbability)||calibratedProbability<c.threshold
                ||!independentSupport||!contextSupport||conflictingEvidence)
            return new Decision(Verdict.INSUFFICIENT_EVIDENCE,"Bu sesi güvenle değerlendiremedim; tekrar dinleyip söyle.");
        return new Decision(Verdict.CONFIRMED_ERROR,coaching(h.edits.get(0).kind));
    }
    private static String coaching(SpeechEngineV2.Kind kind){
        switch(kind){
            case DELETE:return "İşaretlenen sesi atlamadan kelimeyi yavaşça tekrar et.";
            case INSERT:return "İşaretlenen konumda ek ses çıkarmadan tekrar dene.";
            default:return "İşaretlenen sesi örnek telaffuzla karşılaştırıp tekrar dene.";
        }
    }
}
