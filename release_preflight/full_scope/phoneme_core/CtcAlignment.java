package wordquest.speech.acousticlab;
import java.util.Arrays;

/** Standard CTC forced Viterbi alignment, not a pronunciation error classifier. */
public final class CtcAlignment {
    private CtcAlignment(){}
    public static final class Span {
        public final int phoneId, firstFrame, endFrameExclusive;
        Span(int id,int first,int end){phoneId=id;firstFrame=first;endFrameExclusive=end;}
    }
    public static Span[] align(float[][] logits,int[] reference,int blank){
        if(logits==null||reference==null||logits.length==0||reference.length==0||logits.length>3000||reference.length>256)throw new IllegalArgumentException("Invalid length");
        int frames=logits.length,classes=logits[0].length,states=reference.length*2+1;
        if(blank<0||blank>=classes)throw new IllegalArgumentException("Invalid blank");
        int[] labels=new int[states];Arrays.fill(labels,blank);
        for(int i=0;i<reference.length;i++){int id=reference[i];if(id<0||id>=classes||id==blank)throw new IllegalArgumentException("Invalid reference");labels[2*i+1]=id;}
        double[] prev=new double[states];Arrays.fill(prev,Double.NEGATIVE_INFINITY);prev[0]=0;
        byte[][] back=new byte[frames][states];
        for(int t=0;t<frames;t++){
            if(logits[t].length!=classes)throw new IllegalArgumentException("Ragged logits");
            for(float v:logits[t])if(!Float.isFinite(v))throw new IllegalArgumentException("Nonfinite logits");
            double[] next=new double[states];Arrays.fill(next,Double.NEGATIVE_INFINITY);
            for(int j=0;j<states;j++){
                double best=prev[j];byte step=0;
                if(j>0&&prev[j-1]>best){best=prev[j-1];step=1;}
                if(j>1&&labels[j]!=blank&&labels[j]!=labels[j-2]&&prev[j-2]>best){best=prev[j-2];step=2;}
                if(Double.isFinite(best)){next[j]=best+logits[t][labels[j]];back[t][j]=step;}
            }
            prev=next;
        }
        int j=prev[states-1]>=prev[states-2]?states-1:states-2;
        if(!Double.isFinite(prev[j]))return new Span[0];
        int[] first=new int[reference.length],end=new int[reference.length];Arrays.fill(first,-1);
        for(int t=frames-1;t>=0;t--){
            if((j&1)==1){int i=j/2;first[i]=t;if(end[i]==0)end[i]=t+1;}
            j-=back[t][j];
        }
        if(j!=0)throw new IllegalStateException("Invalid traceback");
        Span[] result=new Span[reference.length];
        for(int i=0;i<reference.length;i++){if(first[i]<0||end[i]<=first[i])return new Span[0];result[i]=new Span(reference[i],first[i],end[i]);}
        return result;
    }
}
