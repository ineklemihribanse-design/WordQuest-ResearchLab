package wordquest.speech.acousticlab;

import java.util.*;

/** Experimental shared SpeechLab/Era core. No learner-facing diagnosis until
 * a separate, speaker-disjoint calibration validates each edit type.
 * All scores are raw CTC log-likelihood gains, NOT probabilities. */
public final class SpeechEngineV2 {
    private SpeechEngineV2(){}
    public enum Kind { SUBSTITUTE, DELETE, INSERT }
    public enum Status { EVIDENCE_ONLY, RETRY_AUDIO, UNSUPPORTED }
    public static final class Edit {
        public final Kind kind;
        public final int position,phone;
        Edit(Kind k,int p,int q){kind=k;position=p;phone=q;}
        public String key(){return kind+":"+position+":"+phone;}
    }
    public static final class Hypothesis {
        public final List<Edit> edits;
        public final double gain;
        public final boolean ambiguous;
        public final int[] sequence;
        Hypothesis(List<Edit> e,double g,boolean a,int[] seq){
            edits=Collections.unmodifiableList(new ArrayList<>(e));gain=g;ambiguous=a;sequence=seq.clone();
        }
    }
    public static final class Analysis {
        public final Status status;
        public final int[] independentPhones;
        public final CtcAlignment.Span[] referenceSpans;
        public final List<Hypothesis> ranked;
        public final int referenceVariant;
        public final String reason;
        Analysis(Status s,int[] p,CtcAlignment.Span[] spans,List<Hypothesis> h,int variant,String reason){
            status=s;independentPhones=p.clone();referenceSpans=spans.clone();
            ranked=Collections.unmodifiableList(new ArrayList<>(h));referenceVariant=variant;this.reason=reason;
        }
    }
    private static Analysis unavailable(Status s,String reason){
        return new Analysis(s,new int[0],new CtcAlignment.Span[0],Collections.emptyList(),-1,reason);
    }
    /** Independent greedy CTC decode. Unknown nonblank channels are retained,
     * never converted to the expected target. Fold documented separators first. */
    public static int[] decode(float[][] logits,int blank){
        CtcEvidence.logProbabilities(logits);
        if(blank<0||blank>=logits[0].length)throw new IllegalArgumentException("blank");
        int[] out=new int[logits.length];int n=0,last=-1;
        for(float[] row:logits){
            int best=0;for(int i=1;i<row.length;i++)if(row[i]>row[best])best=i;
            if(best!=last&&best!=blank)out[n++]=best;last=best;
        }
        return Arrays.copyOf(out,n);
    }
    private static double score(double[][] lp,int[] ref,int blank){
        if(ref.length>0)return CtcEvidence.likelihood(lp,ref,blank);
        double sum=0;for(double[] row:lp)sum+=row[blank];return sum;
    }
    private static int[] apply(int[] ref,List<Edit> edits){
        int[] changed=ref.clone();
        ArrayList<Edit> sorted=new ArrayList<>(edits);
        sorted.sort((a,b)->Integer.compare(b.position,a.position));
        for(Edit e:sorted){
            if(e.kind==Kind.SUBSTITUTE){changed[e.position]=e.phone;continue;}
            int p=e.position;
            if(e.kind==Kind.INSERT){
                int[] next=new int[changed.length+1];System.arraycopy(changed,0,next,0,p);
                next[p]=e.phone;System.arraycopy(changed,p,next,p+1,changed.length-p);changed=next;
            }else{
                int[] next=new int[changed.length-1];System.arraycopy(changed,0,next,0,p);
                System.arraycopy(changed,p+1,next,p,changed.length-p-1);changed=next;
            }
        }
        return changed;
    }
    private static boolean distinctPositions(List<Edit> edits,Edit extra){
        for(Edit e:edits)if(e.position==extra.position)return false;return true;
    }
    private static void add(Map<String,Hypothesis> out,double[][] lp,int[] ref,int blank,double base,List<Edit> e,Double known){
        int[] seq=apply(ref,e);if(Arrays.equals(seq,ref))return;
        double value=known==null?score(lp,seq,blank):known;
        if(!Double.isFinite(value))return;
        String key=Arrays.toString(seq);Hypothesis prev=out.get(key);
        boolean ambiguous=prev!=null&&!editKeys(prev.edits).equals(editKeys(e));
        if(prev==null||ambiguous)out.put(key,new Hypothesis(prev==null?e:prev.edits,value-base,ambiguous||(prev!=null&&prev.ambiguous),seq));
    }
    private static Set<String> editKeys(List<Edit> e){Set<String> out=new HashSet<>();for(Edit x:e)out.add(x.key());return out;}
    private static List<Hypothesis> sorted(Map<String,Hypothesis> map){
        ArrayList<Hypothesis> out=new ArrayList<>(map.values());
        out.sort(Comparator.comparingDouble((Hypothesis h)->h.gain).reversed().thenComparing(h->Arrays.toString(h.sequence)));return out;
    }
    /** Prevalidated US/UK reference variants only; same vocabulary, word mapping
     * belongs to the caller. Bounds avoid blocking the mobile UI on long speech.
     * Caller must use a background thread and calibrated audio quality gate. */
    public static Analysis analyze(float[][] logits,int blank,int[] alphabet,int[][] references,boolean audioOk){
        if(!audioOk)return unavailable(Status.RETRY_AUDIO,"recording_quality");
        if(logits==null||logits.length==0||logits.length>250||references==null||references.length==0||references.length>4||alphabet==null||alphabet.length<2||alphabet.length>64)
            return unavailable(Status.UNSUPPORTED,"bounded_input");
        double[][] lp=CtcEvidence.logProbabilities(logits);int classes=lp[0].length;
        if(classes>64||blank<0||blank>=classes)throw new IllegalArgumentException("alphabet");
        int[] candidates=Arrays.stream(alphabet).distinct().sorted().toArray();
        Set<Integer> allowed=new HashSet<>();for(int q:candidates){if(q<0||q>=classes||q==blank)throw new IllegalArgumentException("phone");allowed.add(q);}
        double base=Double.NEGATIVE_INFINITY;int variant=-1;
        for(int i=0;i<references.length;i++){
            int[] ref=references[i];if(ref==null||ref.length==0||ref.length>24)return unavailable(Status.UNSUPPORTED,"reference_length");
            for(int q:ref)if(!allowed.contains(q))return unavailable(Status.UNSUPPORTED,"reference_phone");
            double s=score(lp,ref,blank);if(s>base){base=s;variant=i;}
        }
        int[] heard=decode(logits,blank);
        if(variant<0||!Double.isFinite(base))return new Analysis(Status.UNSUPPORTED,heard,new CtcAlignment.Span[0],Collections.emptyList(),-1,"no_finite_reference");
        int[] ref=references[variant];Map<String,Hypothesis> out=new HashMap<>();
        for(int p=0;p<ref.length;p++){
            double[] gains=CtcEvidence.replacementLikelihoods(lp,ref,blank,p,candidates);
            for(int q=0;q<candidates.length;q++)if(candidates[q]!=ref[p])
                add(out,lp,ref,blank,base,Collections.singletonList(new Edit(Kind.SUBSTITUTE,p,candidates[q])),gains[q]);
            add(out,lp,ref,blank,base,Collections.singletonList(new Edit(Kind.DELETE,p,-1)),null);
        }
        // Exhaustive single insertion over the supplied phone inventory.
        for(int p=0;p<=ref.length;p++)for(int q:candidates)
            add(out,lp,ref,blank,base,Collections.singletonList(new Edit(Kind.INSERT,p,q)),null);
        // Bounded blind search for two/three errors at distinct original sites.
        List<Hypothesis> singles=sorted(out);List<Hypothesis> seeds=new ArrayList<>();
        Map<Integer,Integer> counts=new HashMap<>();
        for(Hypothesis h:singles){
            if(h.ambiguous||h.edits.size()!=1)continue;int p=h.edits.get(0).position;
            if(counts.getOrDefault(p,0)>=2)continue;counts.put(p,counts.getOrDefault(p,0)+1);seeds.add(h);
            if(seeds.size()==12)break;
        }
        for(int i=0;i<seeds.size();i++)for(int j=i+1;j<seeds.size();j++){
            Edit b=seeds.get(j).edits.get(0);List<Edit> e=new ArrayList<>(seeds.get(i).edits);
            if(!distinctPositions(e,b))continue;e.add(b);add(out,lp,ref,blank,base,e,null);
        }
        List<Hypothesis> pairs=new ArrayList<>();
        for(Hypothesis h:sorted(out))if(h.edits.size()==2&&!h.ambiguous){pairs.add(h);if(pairs.size()==8)break;}
        for(Hypothesis h:pairs)for(Hypothesis single:seeds){
            Edit e=single.edits.get(0);if(!distinctPositions(h.edits,e))continue;
            List<Edit> group=new ArrayList<>(h.edits);group.add(e);add(out,lp,ref,blank,base,group,null);
        }
        // Do not surface a legitimate reference variant as an error.
        for(int[] alternative:references)out.remove(Arrays.toString(alternative));
        List<Hypothesis> result=sorted(out);if(result.size()>40)result=new ArrayList<>(result.subList(0,40));
        return new Analysis(Status.EVIDENCE_ONLY,heard,CtcAlignment.align(logits,ref,blank),result,variant,"uncalibrated_no_diagnosis");
    }
}
