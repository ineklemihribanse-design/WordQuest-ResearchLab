package com.wordquest.speechlab.research;
import java.util.*;
final class DecisionCore {
 static final String[] PHONES="AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split(" ");
 static final Set<String> INVENTORY=new HashSet<>(Arrays.asList(PHONES));
 static final class Row {
  final int position,canonical,alternative,unmaskedRank,lo,hi;
  final double canonicalMass,alternativeMass,otherPhoneMass,blankMass,logMargin;
  Row(int p,int c,int a,int rank,int l,int h,double cm,double am,double om,double bm){position=p;canonical=c;alternative=a;unmaskedRank=rank;lo=l;hi=h;canonicalMass=cm;alternativeMass=am;otherPhoneMass=om;blankMass=bm;logMargin=Math.log(Math.max(1e-30,am))-Math.log(Math.max(1e-30,cm));}
 }
 static double logadd(double a,double b){if(a==Double.NEGATIVE_INFINITY)return b;if(b==Double.NEGATIVE_INFINITY)return a;double m=Math.max(a,b);return m+Math.log1p(Math.exp(Math.min(a,b)-m));}
 static List<Row> inspect(float[][] logits,String[] names,int blank,int[] ref){
  int T=logits.length,K=names.length,L=2*ref.length+1;double neg=Double.NEGATIVE_INFINITY;
  if(T<1||T>10000||K<39||blank<0||blank>=K||ref.length<1||ref.length>100||T<ref.length)throw new IllegalArgumentException("unsupported CTC alignment");
  boolean[] isPhone=new boolean[K];Set<String> actual=new HashSet<>();for(int k=0;k<K;k++)if(k!=blank&&INVENTORY.contains(names[k])){isPhone[k]=true;actual.add(names[k]);}
  if(actual.size()!=39)throw new IllegalArgumentException("requires 39 ARPAbet labels");
  int[] states=new int[L];Arrays.fill(states,blank);for(int i=0;i<ref.length;i++){if(ref[i]<0||ref[i]>=K||!isPhone[ref[i]])throw new IllegalArgumentException("reference label");states[2*i+1]=ref[i];}
  double[][] lp=new double[T][K],f=new double[T][L],b=new double[T][L];
  for(int t=0;t<T;t++){if(logits[t].length!=K)throw new IllegalArgumentException("channels");double max=neg;for(float v:logits[t]){if(!Float.isFinite(v))throw new IllegalArgumentException("nonfinite");max=Math.max(max,v);}double sum=0;for(float v:logits[t])sum+=Math.exp(v-max);double z=max+Math.log(sum);for(int k=0;k<K;k++)lp[t][k]=logits[t][k]-z;Arrays.fill(f[t],neg);Arrays.fill(b[t],neg);}
  f[0][0]=lp[0][blank];f[0][1]=lp[0][states[1]];
  for(int t=1;t<T;t++)for(int s=0;s<L;s++){double x=f[t-1][s];if(s>0)x=logadd(x,f[t-1][s-1]);if(s>1&&states[s]!=blank&&states[s]!=states[s-2])x=logadd(x,f[t-1][s-2]);f[t][s]=x+lp[t][states[s]];}
  double z=logadd(f[T-1][L-1],f[T-1][L-2]);if(!Double.isFinite(z))throw new IllegalArgumentException("no feasible alignment");
  b[T-1][L-1]=b[T-1][L-2]=0;
  for(int t=T-2;t>=0;t--)for(int s=0;s<L;s++){double x=b[t+1][s]+lp[t+1][states[s]];if(s+1<L)x=logadd(x,b[t+1][s+1]+lp[t+1][states[s+1]]);if(s+2<L&&states[s+2]!=blank&&states[s+2]!=states[s])x=logadd(x,b[t+1][s+2]+lp[t+1][states[s+2]]);b[t][s]=x;}
  ArrayList<Row> result=new ArrayList<>();
  for(int i=0;i<ref.length;i++){int s=2*i+1,c=ref[i];double[] mean=new double[K];double sum=0;int lo=T,hi=-1;for(int t=0;t<T;t++){double w=Math.exp(Math.min(0,f[t][s]+b[t][s]-z));sum+=w;if(w>=.1){lo=Math.min(lo,t);hi=Math.max(hi,t+1);}for(int k=0;k<K;k++)mean[k]+=w*Math.exp(lp[t][k]);}if(!(sum>0)||hi<0)continue;for(int k=0;k<K;k++)mean[k]/=sum;
   int alt=-1,rank=1;double other=0;for(int k=0;k<K;k++)if(isPhone[k]&&k!=c){other+=mean[k];if(alt<0||mean[k]>mean[alt])alt=k;if(mean[k]>mean[c])rank++;}
   result.add(new Row(i,c,alt,rank,lo,hi,mean[c],mean[alt],other,mean[blank]));}
  return result;
 }
}
