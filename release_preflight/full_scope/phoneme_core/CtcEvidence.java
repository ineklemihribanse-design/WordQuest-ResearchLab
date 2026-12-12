package wordquest.speech.acousticlab;
import java.util.Arrays;

/** Uncalibrated CTC likelihood of a fixed reference and alternative phones.
 * Not a classifier. Unknown output channels are retained in the normalization.
 */
public final class CtcEvidence {
    private CtcEvidence(){}
    private static double add(double a,double b){
        if(a==Double.NEGATIVE_INFINITY)return b;
        if(b==Double.NEGATIVE_INFINITY)return a;
        double m=Math.max(a,b);return m+Math.log1p(Math.exp(-Math.abs(a-b)));
    }
    /** Project the CTC alphabet onto phones plus blank: sum the probability of
     * every explicitly documented non-phone separator into blank at each frame.
     * Collapsing a path then removing separators is equivalent to collapsing
     * the projected path. Repeated phones separated by a delimiter remain
     * distinct. Unknown channels are NOT removed. Input remains unchanged.
     * Keep the original frame clock and channel indices.
     */
    public static float[][] foldSeparators(float[][] logits,int blank,int... separators){
        if(logits==null||logits.length==0||logits.length>600||logits[0]==null||logits[0].length<2||logits[0].length>64||separators==null)
            throw new IllegalArgumentException("Invalid projection");
        int classes=logits[0].length;
        if(blank<0||blank>=classes)throw new IllegalArgumentException("Invalid blank");
        boolean[] merge=new boolean[classes];merge[blank]=true;
        for(int s:separators){
            if(s<0||s>=classes||merge[s])throw new IllegalArgumentException("Invalid separator");
            merge[s]=true;
        }
        float[][] out=new float[logits.length][classes];
        for(int t=0;t<logits.length;t++){
            float[] row=logits[t];if(row==null||row.length!=classes)throw new IllegalArgumentException("Ragged logits");
            double combined=Double.NEGATIVE_INFINITY;
            for(int i=0;i<classes;i++){
                if(!Float.isFinite(row[i]))throw new IllegalArgumentException("Nonfinite logit");
                if(merge[i])combined=add(combined,row[i]);
                out[t][i]=merge[i]?-Float.MAX_VALUE:row[i];
            }
            out[t][blank]=(float)Math.min(Float.MAX_VALUE,combined);
        }
        return out;
    }
    public static double[][] logProbabilities(float[][] logits){
        if(logits==null||logits.length==0||logits.length>3000||logits[0]==null||logits[0].length<2||logits[0].length>256)throw new IllegalArgumentException("Invalid shape");
        int classes=logits[0].length;double[][] result=new double[logits.length][classes];
        for(int t=0;t<logits.length;t++){
            if(logits[t]==null||logits[t].length!=classes)throw new IllegalArgumentException("Ragged logits");
            double m=Double.NEGATIVE_INFINITY;
            for(float x:logits[t]){if(!Float.isFinite(x))throw new IllegalArgumentException("Nonfinite logit");m=Math.max(m,x);}
            double z=0;for(float x:logits[t])z+=Math.exp(x-m);
            double lz=m+Math.log(z);
            for(int k=0;k<classes;k++)result[t][k]=logits[t][k]-lz;
        }return result;
    }
    public static double likelihood(double[][] logp,int[] ref,int blank){
        if(logp==null||logp.length==0||ref==null||ref.length==0||ref.length>256)throw new IllegalArgumentException("Invalid length");
        int classes=logp[0].length;
        if(blank<0||blank>=classes)throw new IllegalArgumentException("Invalid blank");
        int states=ref.length*2+1;int[] ids=new int[states];Arrays.fill(ids,blank);
        for(int k=0;k<ref.length;k++){if(ref[k]<0||ref[k]>=classes||ref[k]==blank)throw new IllegalArgumentException("Invalid phone");ids[k*2+1]=ref[k];}
        double[] prev=new double[states],next=new double[states];Arrays.fill(prev,Double.NEGATIVE_INFINITY);prev[0]=0;
        for(double[] frame:logp){
            if(frame==null||frame.length!=classes)throw new IllegalArgumentException("Ragged log probabilities");
            for(double v:frame)if(Double.isNaN(v)||v>1e-8)throw new IllegalArgumentException("Invalid log probability");
            for(int j=0;j<states;j++){
                double p=prev[j];if(j>0)p=add(p,prev[j-1]);
                if(j>1&&ids[j]!=blank&&ids[j]!=ids[j-2])p=add(p,prev[j-2]);
                next[j]=p+frame[ids[j]];
            }
            double[] swap=prev;prev=next;next=swap;
        }
        return add(prev[states-1],prev[states-2]);
    }
    /** Exact single-position replacement likelihoods with shared prefix/suffix
     * tables. Each path visits the replacement state once in one contiguous run;
     * accumulate its entry, self-loop, and exit exactly once. Repeated adjacent
     * labels still require blank separation. Scores follow candidates' order.
     * Complexity O(T*(reference length + candidate count)).
     */
    public static double[] replacementLikelihoods(double[][] logp,int[] ref,int blank,int pos,int[] candidates){
        if(logp==null||logp.length<1||logp.length>400||logp[0]==null||ref==null||ref.length<1||ref.length>120||pos<0||pos>=ref.length||candidates==null||candidates.length<1||candidates.length>64)throw new IllegalArgumentException("Invalid replacement dimensions");
        int frames=logp.length,classes=logp[0].length,states=ref.length*2+1,mid=2*pos+1;
        if(classes<2||classes>64||blank<0||blank>=classes)throw new IllegalArgumentException("Invalid vocabulary");
        int[] labels=new int[states];Arrays.fill(labels,blank);
        for(int i=0;i<ref.length;i++){
            if(ref[i]<0||ref[i]>=classes||ref[i]==blank)throw new IllegalArgumentException("Invalid reference");
            labels[2*i+1]=ref[i];
        }
        for(int id:candidates)if(id<0||id>=classes||id==blank)throw new IllegalArgumentException("Invalid candidate");
        for(double[] row:logp){
            if(row==null||row.length!=classes)throw new IllegalArgumentException("Ragged probabilities");
            for(double v:row)if(Double.isNaN(v)||v>1e-8)throw new IllegalArgumentException("Invalid probability");
        }
        // Prefix is unaffected by replacing the middle phone, as is the suffix.
        double[][] f=new double[frames][mid],b=new double[frames][states-mid-1];
        for(double[] row:f)Arrays.fill(row,Double.NEGATIVE_INFINITY);
        for(double[] row:b)Arrays.fill(row,Double.NEGATIVE_INFINITY);
        f[0][0]=logp[0][blank];if(mid>1)f[0][1]=logp[0][labels[1]];
        for(int t=1;t<frames;t++)for(int j=0;j<mid;j++){
            double v=f[t-1][j];
            if(j>0)v=add(v,f[t-1][j-1]);
            if(j>1&&labels[j]!=blank&&labels[j]!=labels[j-2])v=add(v,f[t-1][j-2]);
            f[t][j]=v+logp[t][labels[j]];
        }
        int suffix=states-mid-1;
        b[frames-1][suffix-1]=0;if(suffix>1)b[frames-1][suffix-2]=0;
        for(int t=frames-2;t>=0;t--)for(int j=mid+1;j<states;j++){
            int k=j-mid-1;
            double v=b[t+1][k]+logp[t+1][labels[j]];
            if(j+1<states)v=add(v,b[t+1][k+1]+logp[t+1][labels[j+1]]);
            if(j+2<states&&labels[j+2]!=blank&&labels[j+2]!=labels[j])
                v=add(v,b[t+1][k+2]+logp[t+1][labels[j+2]]);
            b[t][k]=v;
        }
        double[] result=new double[candidates.length];
        for(int i=0;i<candidates.length;i++){
            int id=candidates[i];
            double run=Double.NEGATIVE_INFINITY,total=Double.NEGATIVE_INFINITY;
            for(int t=0;t<frames;t++){
                double entry=t==0?(pos==0?0:Double.NEGATIVE_INFINITY):f[t-1][mid-1];
                if(t>0&&pos>0&&id!=ref[pos-1])entry=add(entry,f[t-1][mid-2]);
                run=add(run,entry)+logp[t][id];
                if(t==frames-1){
                    if(pos==ref.length-1)total=add(total,run);
                }else{
                    double exit=b[t+1][0]+logp[t+1][blank];
                    if(pos+1<ref.length&&id!=ref[pos+1])exit=add(exit,b[t+1][1]+logp[t+1][ref[pos+1]]);
                    total=add(total,run+exit);
                }
            }
            result[i]=total;
        }
        return result;
    }
    /** Reference-conditioned forward/backward occupancy over every valid CTC
     * alignment. Not an actual-phone posterior or pronunciation probability.
     * Each row corresponds to a reference phone; each column is one frame.
     * Null means impossible alignment. Bound memory and CPU explicitly.
     */
    public static double[][] phoneOccupancy(double[][] logp,int[] ref,int blank){
        if(logp==null||logp.length<1||logp.length>400||ref==null||ref.length<1||ref.length>120||logp[0]==null)throw new IllegalArgumentException("Invalid occupancy dimensions");
        int frames=logp.length,classes=logp[0].length,states=ref.length*2+1;
        if(classes<2||classes>64||blank<0||blank>=classes)throw new IllegalArgumentException("Invalid vocabulary");
        int[] labels=new int[states];Arrays.fill(labels,blank);
        for(int i=0;i<ref.length;i++){
            if(ref[i]<0||ref[i]>=classes||ref[i]==blank)throw new IllegalArgumentException("Invalid reference");
            labels[2*i+1]=ref[i];
        }
        for(double[] row:logp){
            if(row==null||row.length!=classes)throw new IllegalArgumentException("Ragged probabilities");
            for(double v:row)if(Double.isNaN(v)||v>1e-8)throw new IllegalArgumentException("Invalid probability");
        }
        double[][] forward=new double[frames][states],backward=new double[frames][states];
        for(double[] row:forward)Arrays.fill(row,Double.NEGATIVE_INFINITY);
        for(double[] row:backward)Arrays.fill(row,Double.NEGATIVE_INFINITY);
        forward[0][0]=logp[0][blank];forward[0][1]=logp[0][ref[0]];
        for(int t=1;t<frames;t++)for(int j=0;j<states;j++){
            double v=forward[t-1][j];
            if(j>0)v=add(v,forward[t-1][j-1]);
            if(j>1&&labels[j]!=blank&&labels[j]!=labels[j-2])v=add(v,forward[t-1][j-2]);
            forward[t][j]=v+logp[t][labels[j]];
        }
        double z=add(forward[frames-1][states-1],forward[frames-1][states-2]);
        if(!Double.isFinite(z))return null;
        backward[frames-1][states-1]=backward[frames-1][states-2]=0;
        for(int t=frames-2;t>=0;t--)for(int j=0;j<states;j++){
            double v=backward[t+1][j]+logp[t+1][labels[j]];
            if(j+1<states)v=add(v,backward[t+1][j+1]+logp[t+1][labels[j+1]]);
            if(j+2<states&&labels[j+2]!=blank&&labels[j+2]!=labels[j])
                v=add(v,backward[t+1][j+2]+logp[t+1][labels[j+2]]);
            backward[t][j]=v;
        }
        double[][] result=new double[ref.length][frames];
        for(int i=0;i<ref.length;i++)for(int t=0;t<frames;t++)
            result[i][t]=Math.min(1,Math.exp(forward[t][2*i+1]+backward[t][2*i+1]-z));
        return result;
    }
    /** Average acoustic mass over alignment uncertainty. Unknown channels
     * remain competitors. This score is deliberately not called a confidence.
     */
    public static double[] weightedPhoneMass(double[][] logp,double[] weights){
        if(logp==null||logp.length==0||logp.length>400||weights==null||weights.length!=logp.length||logp[0]==null)throw new IllegalArgumentException("Invalid weights");
        double[] mass=new double[logp[0].length];double sum=0;
        for(int t=0;t<weights.length;t++){
            double w=weights[t];
            if(!Double.isFinite(w)||w<0||w>1||logp[t]==null||logp[t].length!=mass.length)throw new IllegalArgumentException("Invalid weighted frame");
            sum+=w;
            for(int k=0;k<mass.length;k++){
                double v=logp[t][k];if(Double.isNaN(v)||v>1e-8)throw new IllegalArgumentException("Invalid probability");
                mass[k]+=w*Math.exp(v);
            }
        }
        if(sum<=0)throw new IllegalArgumentException("Empty occupancy");
        for(int k=0;k<mass.length;k++)mass[k]/=sum;
        return mass;
    }
    /** Local evidence within a forced span: conditional nonblank candidate mass.
     * Not a calibrated pronunciation probability; a forced span can be wrong.
     */
    public static final class LocalEvidence {
        public final int bestId;
        public final double targetShare,bestShare,nonblankMass;
        LocalEvidence(int id,double target,double best,double mass){bestId=id;targetShare=target;bestShare=best;nonblankMass=mass;}
    }
    public static LocalEvidence local(double[][] logp,int first,int end,int target,int blank,int[] candidates){
        if(logp==null||first<0||end<=first||end>logp.length||logp[first]==null||candidates==null||candidates.length<2)throw new IllegalArgumentException("Invalid span");
        int classes=logp[first].length;
        if(target<0||target>=classes||blank<0||blank>=classes||target==blank)throw new IllegalArgumentException("Invalid target");
        boolean[] allowed=new boolean[classes];
        for(int id:candidates){if(id<0||id>=classes||id==blank)throw new IllegalArgumentException("Invalid candidate");allowed[id]=true;}
        if(!allowed[target])throw new IllegalArgumentException("Missing target");
        double[] mass=new double[classes];double total=0,nonblank=0;
        for(int t=first;t<end;t++){
            if(logp[t]==null||logp[t].length!=classes)throw new IllegalArgumentException("Invalid frame");
            for(int id=0;id<classes;id++){
                double v=logp[t][id];
                if(Double.isNaN(v)||v>1e-8)throw new IllegalArgumentException("Invalid log probability");
                double prob=Math.exp(v);
                if(id!=blank)nonblank+=prob;
                if(allowed[id]){mass[id]+=prob;total+=prob;}
            }
        }
        int best=-1;
        for(int id=0;id<classes;id++)if(allowed[id]&&id!=target&&(best<0||mass[id]>mass[best]))best=id;
        if(best<0||total<=0)return new LocalEvidence(-1,Double.NaN,Double.NaN,nonblank/(end-first));
        return new LocalEvidence(best,mass[target]/total,mass[best]/total,nonblank/(end-first));
    }
    /** Conservative evidence requirement for a forced span, not a calibrated
     * correctness decision. All nonblank channels (including unknowns) compete.
     * Require both absolute target support and dominance of nonblank mass.
     */
    public static boolean supportedSpan(double[][] logp,int first,int end,int target,int blank){
        if(logp==null||first<0||end<=first||end>logp.length||logp[first]==null)throw new IllegalArgumentException("Invalid span");
        int classes=logp[first].length;
        if(target<0||target>=classes||blank<0||blank>=classes||target==blank)throw new IllegalArgumentException("Invalid target");
        double targetMass=0,otherMass=0,peak=0;
        for(int t=first;t<end;t++){
            double[] row=logp[t];
            if(row==null||row.length!=classes)throw new IllegalArgumentException("Invalid frame");
            for(int id=0;id<classes;id++){
                double v=row[id];
                if(Double.isNaN(v)||v>1e-8)throw new IllegalArgumentException("Invalid log probability");
                double mass=Math.exp(v);
                if(id==target){targetMass+=mass;peak=Math.max(peak,mass);}
                else if(id!=blank)otherMass+=mass;
            }
        }
        return targetMass/(end-first)>=.10&&peak>=.20&&targetMass>=otherMass&&targetMass>0;
    }
    /** Bounded CTC prefix beam search; combines equivalent paths instead of framewise argmax.
     * Keeps unknown channels in the search. Output likelihood is not a calibrated score.
     */
    private static final class Prefix {
        // Persistent prefix: extension shares its immutable history instead of copying it.
        // No global interning table retains pruned hypotheses.
        final Prefix parent;
        final int last,length,hash;
        Prefix(){parent=null;last=-1;length=0;hash=1;}
        private Prefix(Prefix p,int id){parent=p;last=id;length=p.length+1;hash=31*p.hash+id;}
        Prefix extend(int id){return new Prefix(this,id);}
        int[] toArray(){int[] out=new int[length];Prefix p=this;for(int i=length-1;i>=0;i--){out[i]=p.last;p=p.parent;}return out;}
        public int hashCode(){return hash;}
        public boolean equals(Object o){
            if(this==o)return true;
            if(!(o instanceof Prefix))return false;
            Prefix a=this,b=(Prefix)o;
            if(a.hash!=b.hash||a.length!=b.length)return false;
            while(a!=b&&a.length>0){if(a.last!=b.last)return false;a=a.parent;b=b.parent;}
            return true;
        }
    }
    private static final class Beam {
        double blank=Double.NEGATIVE_INFINITY,nonblank=Double.NEGATIVE_INFINITY;
        double rank=Double.NEGATIVE_INFINITY,rawMass=Double.NEGATIVE_INFINITY;
        double total(){return add(blank,nonblank);}
    }
    public static final class Candidate {
        private final int[] phones;
        public final double beamLogMass;
        Candidate(int[] ids,double mass){phones=ids.clone();beamLogMass=mass;}
        public int[] phones(){return phones.clone();}
    }
    public static int[] decode(float[][] logits,int blank,int width){
        return decodeCandidates(logits,blank,width,1)[0].phones();
    }
    /** Return distinct surviving prefixes with their truncated beam log mass.
     * The gap is a search diagnostic, never a calibrated probability or confidence.
     */
    public static Candidate[] decodeCandidates(float[][] logits,int blank,int width,int limit){
        return decodeRanked(logits,blank,width,limit,0);
    }
    /** Experimental length-regularized decoding. A penalty applies once per emitted
     * token, never once per frame. It does not change the CTC probabilities or
     * blank/repeat transitions. Retain all output channels, including unknowns.
     * Do not use penalized hypotheses as calibrated pronunciation evidence.
     */
    public static int[] decodeWithLengthPenalty(float[][] logits,int blank,int width,double penalty){
        return decodeRanked(logits,blank,width,1,penalty)[0].phones();
    }
    private static Candidate[] decodeRanked(float[][] logits,int blank,int width,int limit,double penalty){
        if(!Double.isFinite(penalty)||penalty<0||penalty>4)throw new IllegalArgumentException("Invalid length penalty");
        if(limit<1||limit>width)throw new IllegalArgumentException("Invalid candidate limit");
        if(width<1||width>32||logits==null||logits.length>600)throw new IllegalArgumentException("Invalid decoder bound");
        double[][] logp=logProbabilities(logits);
        if(blank<0||blank>=logp[0].length||logp[0].length>64)throw new IllegalArgumentException("Invalid decoder vocabulary");
        java.util.Map<Prefix,Beam> active=new java.util.LinkedHashMap<>();
        Beam initial=new Beam();initial.blank=0;active.put(new Prefix(),initial);
        for(double[] frame:logp){
            java.util.Map<Prefix,Beam> next=new java.util.LinkedHashMap<>();
            for(java.util.Map.Entry<Prefix,Beam> entry:active.entrySet()){
                Prefix prefix=entry.getKey();Beam prior=entry.getValue();
                Beam same=next.computeIfAbsent(prefix,k->new Beam());
                double priorTotal=prior.total();
                same.blank=add(same.blank,priorTotal+frame[blank]);
                int last=prefix.last;
                for(int id=0;id<frame.length;id++){
                    if(id==blank)continue;
                    if(id==last)same.nonblank=add(same.nonblank,prior.nonblank+frame[id]);
                    double source=id==last?prior.blank:priorTotal;
                    if(source==Double.NEGATIVE_INFINITY)continue;
                    Beam extended=next.computeIfAbsent(prefix.extend(id),k->new Beam());
                    extended.nonblank=add(extended.nonblank,source+frame[id]);
                }
            }
            java.util.List<java.util.Map.Entry<Prefix,Beam>> sorted=new java.util.ArrayList<>(next.entrySet());
            // Scores stop changing before sorting; calculate log-sum only once per candidate.
            for(java.util.Map.Entry<Prefix,Beam> e:sorted){
                Beam value=e.getValue();value.rawMass=value.total();
                value.rank=value.rawMass-penalty*e.getKey().length;
            }
            sorted.sort((a,b)->Double.compare(b.getValue().rank,a.getValue().rank));
            active.clear();
            for(int i=0;i<Math.min(width,sorted.size());i++)active.put(sorted.get(i).getKey(),sorted.get(i).getValue());
        }
        Candidate[] result=new Candidate[Math.min(limit,active.size())];
        int i=0;
        for(java.util.Map.Entry<Prefix,Beam> e:active.entrySet()){
            if(i==result.length)break;
            result[i++]=new Candidate(e.getKey().toArray(),e.getValue().rawMass);
        }
        return result;
    }
    /** Compare distinct candidate phone sequences, ignoring only a known separator.
     * If no distinct runner-up survives, uncertainty is not measurable.
     */
    private static boolean isSeparator(int id,int[] separators){
        for(int s:separators)if(id==s)return true;return false;
    }
    public static double distinctMargin(Candidate[] candidates,int... separators){
        if(candidates==null||candidates.length==0||candidates[0]==null)throw new IllegalArgumentException("Missing candidates");
        int[] first=Arrays.stream(candidates[0].phones).filter(id->!isSeparator(id,separators)).toArray();
        for(int i=1;i<candidates.length;i++){
            Candidate c=candidates[i];if(c==null)throw new IllegalArgumentException("Missing candidate");
            if(!Arrays.equals(first,Arrays.stream(c.phones).filter(id->!isSeparator(id,separators)).toArray()))
                return candidates[0].beamLogMass-c.beamLogMass;
        }
        return Double.NaN;
    }
    private static double sequenceLikelihood(double[][] logp,int[] sequence,int blank){
        if(sequence.length>0)return likelihood(logp,sequence,blank);
        double mass=0;for(double[] row:logp)mass+=row[blank];return mass;
    }
    public static final class ExactRanking{
        private final Candidate[] candidates;
        private final double[] scores;
        private ExactRanking(Candidate[] c,double[] s){candidates=c.clone();scores=s.clone();}
        public int size(){return candidates.length;}
        public Candidate candidate(int index){return candidates[index];}
        public double score(int index){return scores[index];}
        public double margin(){return scores.length>=2&&Double.isFinite(scores[0])&&Double.isFinite(scores[1])?scores[0]-scores[1]:Double.NaN;}
    }
    /** Re-evaluate all surviving distinct phone-only sequences by exact CTC
     * forward probability. The beam can have lost probability mass or omitted
     * sequences, so this is a bounded reranking, not a global optimum.
     * Call with phone-projected logits, never unprojected delimiter channels.
     */
    public static ExactRanking exactRerank(float[][] projected,int blank,Candidate[] candidates,int... separators){
        if(candidates==null||candidates.length==0||candidates.length>8||projected==null||projected.length==0||projected.length>400)return null;
        for(Candidate c:candidates)if(c==null||c.phones.length>120)return null;
        double[][] logp=logProbabilities(projected);
        if(blank<0||blank>=logp[0].length)throw new IllegalArgumentException("Invalid blank");
        java.util.List<Candidate> unique=new java.util.ArrayList<>();
        java.util.List<Double> masses=new java.util.ArrayList<>();
        for(Candidate candidate:candidates){
            int[] phones=Arrays.stream(candidate.phones).filter(id->!isSeparator(id,separators)).toArray();
            boolean exists=false;for(Candidate c:unique)if(Arrays.equals(c.phones,phones)){exists=true;break;}
            if(exists)continue;
            double score=sequenceLikelihood(logp,phones,blank);
            if(!Double.isFinite(score))continue;
            unique.add(new Candidate(phones,candidate.beamLogMass));masses.add(score);
        }
        if(unique.isEmpty())return null;
        Integer[] order=new Integer[unique.size()];for(int i=0;i<order.length;i++)order[i]=i;
        Arrays.sort(order,(a,b)->Double.compare(masses.get(b),masses.get(a)));
        Candidate[] ranked=new Candidate[order.length];double[] scores=new double[order.length];
        for(int i=0;i<order.length;i++){ranked[i]=unique.get(order[i]);scores[i]=masses.get(order[i]);}
        return new ExactRanking(ranked,scores);
    }
    /** Exact forward likelihood for the surviving beam candidates only.
     * A pruned beam can omit better sequences; this is a conservative second check,
     * not a posterior probability. A negative result means the original top
     * candidate lost to another evaluated sequence. Bound analysis work explicitly.
     */
    public static double exactCandidateMargin(float[][] logits,int blank,Candidate[] candidates,int... separators){
        if(candidates==null||candidates.length<2||candidates.length>8)return Double.NaN;
        if(logits==null||logits.length==0||logits.length>400)return Double.NaN;
        for(Candidate c:candidates)if(c==null||c.phones.length>120)return Double.NaN;
        double[][] logp=logProbabilities(logits);
        if(blank<0||blank>=logp[0].length)throw new IllegalArgumentException("Invalid blank");
        int[] first=Arrays.stream(candidates[0].phones).filter(id->!isSeparator(id,separators)).toArray();
        double top=sequenceLikelihood(logp,candidates[0].phones,blank),other=Double.NEGATIVE_INFINITY;
        for(int i=1;i<candidates.length;i++){
            int[] option=candidates[i].phones;
            if(Arrays.equals(first,Arrays.stream(option).filter(id->!isSeparator(id,separators)).toArray()))continue;
            other=Math.max(other,sequenceLikelihood(logp,option,blank));
        }
        return Double.isFinite(top)&&Double.isFinite(other)?top-other:Double.NaN;
    }
    public enum EditKind { MATCH, SUBSTITUTE, DELETE, INSERT }
    public static final class Edit {
        public final EditKind kind;
        public final int referenceIndex,observedIndex;
        Edit(EditKind k,int r,int o){kind=k;referenceIndex=r;observedIndex=o;}
    }
    public static final class EditResult {
        public final Edit[] edits;
        public final int distance;
        public final boolean ambiguous;
        EditResult(Edit[] e,int d,boolean a){edits=e;distance=d;ambiguous=a;}
    }
    /** Minimum phone edit alignment, with ties flagged rather than asserted as error positions. */
    public static EditResult edits(int[] reference,int[] observed){
        if(reference==null||observed==null||reference.length==0||reference.length>256||observed.length>600)throw new IllegalArgumentException("Invalid edit input");
        for(int id:reference)if(id<0)throw new IllegalArgumentException("Invalid reference id");
        for(int id:observed)if(id<0)throw new IllegalArgumentException("Invalid observed id");
        int n=reference.length,m=observed.length;
        int[][] cost=new int[n+1][m+1],ways=new int[n+1][m+1];
        ways[0][0]=1;
        for(int i=1;i<=n;i++){cost[i][0]=i;ways[i][0]=1;}
        for(int j=1;j<=m;j++){cost[0][j]=j;ways[0][j]=1;}
        for(int i=1;i<=n;i++)for(int j=1;j<=m;j++){
            int sub=cost[i-1][j-1]+(reference[i-1]==observed[j-1]?0:1),del=cost[i-1][j]+1,ins=cost[i][j-1]+1;
            int best=Math.min(sub,Math.min(del,ins));cost[i][j]=best;
            ways[i][j]=Math.min(2,(sub==best?ways[i-1][j-1]:0)+(del==best?ways[i-1][j]:0)+(ins==best?ways[i][j-1]:0));
        }
        java.util.List<Edit> reverse=new java.util.ArrayList<>();
        int i=n,j=m;
        while(i>0||j>0){
            if(i>0&&j>0&&cost[i][j]==cost[i-1][j-1]+(reference[i-1]==observed[j-1]?0:1)){
                reverse.add(new Edit(reference[i-1]==observed[j-1]?EditKind.MATCH:EditKind.SUBSTITUTE,i-1,j-1));i--;j--;
            }else if(i>0&&cost[i][j]==cost[i-1][j]+1){
                reverse.add(new Edit(EditKind.DELETE,i-1,-1));i--;
            }else{reverse.add(new Edit(EditKind.INSERT,i,j-1));j--;}
        }
        java.util.Collections.reverse(reverse);
        return new EditResult(reverse.toArray(new Edit[0]),cost[n][m],ways[n][m]>1);
    }
    /** A second context for each unambiguous edit: keep the other observed
     * phones and revert just this edit to the expected form. Positive gain
     * favors the decoded difference in the context of the other observed sounds.
     * This is still model evidence, not a calibrated diagnosis.
     */
    public static Comparison[] observedContext(double[][] logp,int[] reference,int[] observed,int blank){
        if(reference==null||observed==null||reference.length>120||observed.length>120||logp==null||logp.length==0||logp.length>400)
            throw new IllegalArgumentException("Invalid observed context");
        EditResult aligned=edits(reference,observed);
        Comparison[] result=new Comparison[aligned.edits.length];
        if(aligned.ambiguous||aligned.distance>12)return result;
        double original=sequenceLikelihood(logp,observed,blank);
        int cursor=0;
        for(int i=0;i<aligned.edits.length;i++){
            Edit e=aligned.edits[i];int[] restored;
            switch(e.kind){
                case MATCH:cursor++;continue;
                case SUBSTITUTE:
                    restored=observed.clone();restored[cursor]=reference[e.referenceIndex];cursor++;break;
                case INSERT:
                    restored=new int[observed.length-1];
                    System.arraycopy(observed,0,restored,0,cursor);
                    System.arraycopy(observed,cursor+1,restored,cursor,observed.length-cursor-1);
                    cursor++;break;
                case DELETE:
                    restored=new int[observed.length+1];
                    System.arraycopy(observed,0,restored,0,cursor);
                    restored[cursor]=reference[e.referenceIndex];
                    System.arraycopy(observed,cursor,restored,cursor+1,observed.length-cursor);break;
                default:throw new IllegalStateException("Unexpected edit");
            }
            result[i]=new Comparison(sequenceLikelihood(logp,restored,blank),original);
        }
        return result;
    }
    /** Evaluate one hypothesized edit against the unchanged full reference on the same recording. */
    public static Comparison compareEdit(double[][] logp,int[] ref,int blank,EditKind kind,int pos,int candidate){
        if(ref==null||ref.length==0||ref.length>120||kind==null||kind==EditKind.MATCH||pos<0||pos>ref.length||(kind!=EditKind.INSERT&&pos==ref.length))throw new IllegalArgumentException("Invalid hypothesis");
        if((kind==EditKind.INSERT||kind==EditKind.SUBSTITUTE)&&(candidate<0||candidate==blank||candidate>=logp[0].length))throw new IllegalArgumentException("Invalid candidate");
        double original=likelihood(logp,ref,blank);
        int[] variant;
        switch(kind){
            case SUBSTITUTE:
                if(candidate==ref[pos])throw new IllegalArgumentException("Same phone");
                variant=ref.clone();variant[pos]=candidate;break;
            case INSERT:
                variant=new int[ref.length+1];System.arraycopy(ref,0,variant,0,pos);variant[pos]=candidate;System.arraycopy(ref,pos,variant,pos+1,ref.length-pos);break;
            case DELETE:
                variant=new int[ref.length-1];System.arraycopy(ref,0,variant,0,pos);System.arraycopy(ref,pos+1,variant,pos,ref.length-pos-1);break;
            default:throw new IllegalArgumentException("Invalid hypothesis");
        }
        double alternative;
        if(variant.length==0){alternative=0;for(double[] row:logp)alternative+=row[blank];}
        else alternative=likelihood(logp,variant,blank);
        return new Comparison(original,alternative);
    }
    public static final class Comparison {
        public final double reference,alternative,gain;
        Comparison(double r,double a){reference=r;alternative=a;gain=Double.isFinite(r)&&Double.isFinite(a)?a-r:Double.NaN;}
    }
    public static Comparison compare(float[][] logits,int[] reference,int blank,int position,int alternative){
        if(reference==null||position<0||position>=reference.length||alternative==blank||alternative==reference[position])throw new IllegalArgumentException("Invalid contrast");
        double[][] logp=logProbabilities(logits);
        int[] changed=reference.clone();changed[position]=alternative;
        return new Comparison(likelihood(logp,reference,blank),likelihood(logp,changed,blank));
    }
}
