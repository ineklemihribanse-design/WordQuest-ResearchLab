package com.wordquest.speechlab.research;
import java.io.*;
import java.util.*;
/** Same deterministic frontend for host training and Android inference, no reference stress or word ID. */
final class StressFeatures {
 static final int DIM=34,FRAMES=40,WIN=480;
 static double[] extract(short[] pcm){
  if(pcm.length<2880||pcm.length>32000)throw new IllegalArgumentException("word length");
  double[] e=new double[FRAMES],pitch=new double[FRAMES],periodic=new double[FRAMES],zcr=new double[FRAMES];Arrays.fill(pitch,Double.NaN);
  double[] x=new double[WIN];double total=0;
  for(int t=0;t<FRAMES;t++){
   int center=(int)Math.round((t+.5)*pcm.length/FRAMES);double sum=0,mean=0;int crossings=0;
   for(int j=0;j<WIN;j++){int k=center+j-WIN/2;x[j]=k>=0&&k<pcm.length?pcm[k]/32768.:0;mean+=x[j];sum+=x[j]*x[j];if(j>0&&x[j]*x[j-1]<0)crossings++;}
   total+=sum;e[t]=10*Math.log10(Math.max(sum/WIN,1e-10));zcr[t]=crossings/(double)WIN;mean/=WIN;
   for(int j=0;j<WIN;j++)x[j]-=mean;
   double[] ac=new double[247];
   for(int lag=31;lag<=246;lag++){double xy=0,xx=0,yy=0;for(int j=0;j<WIN-lag;j++){double a=x[j],b=x[j+lag];xy+=a*b;xx+=a*a;yy+=b*b;}ac[lag]=xy/Math.sqrt(Math.max(1e-16,xx*yy));}
   double best=0;for(int lag=32;lag<=245;lag++)if(ac[lag]>=ac[lag-1]&&ac[lag]>=ac[lag+1])best=Math.max(best,ac[lag]);
   int picked=-1;for(int lag=32;lag<=245;lag++)if(ac[lag]>=.55&&ac[lag]>=best*.9&&ac[lag]>=ac[lag-1]&&ac[lag]>=ac[lag+1]){picked=lag;break;}
   if(picked>0&&e[t]>-55){pitch[t]=12*Math.log(16000./picked)/Math.log(2);periodic[t]=ac[picked];}
  }
  if(total/(FRAMES*WIN)<2.5e-7)throw new IllegalArgumentException("silent word");
  double em=median(e,0,FRAMES),pm=median(pitch,0,FRAMES);for(int i=0;i<FRAMES;i++){e[i]-=em;if(Double.isFinite(pitch[i])&&Double.isFinite(pm))pitch[i]-=pm;}
  double[] f=new double[DIM];int n=0;
  for(int i=0;i<8;i++){int a=i*5,b=a+5;f[n++]=median(e,a,b);double p=median(pitch,a,b);f[n++]=Double.isFinite(p)?p:0;int voiced=0;double z=0;for(int j=a;j<b;j++){if(Double.isFinite(pitch[j]))voiced++;z+=zcr[j];}f[n++]=voiced/5.;f[n++]=z/5.;}
  f[n++]=median(e,0,20)-median(e,20,40);double p1=median(pitch,0,20),p2=median(pitch,20,40);f[n++]=Double.isFinite(p1)&&Double.isFinite(p2)?p1-p2:0;
  if(n!=DIM)throw new IllegalStateException("feature dimension");for(double v:f)if(!Double.isFinite(v))throw new IllegalArgumentException("nonfinite feature");return f;
 }
 static double median(double[] a,int lo,int hi){double[] b=new double[hi-lo];int n=0;for(int i=lo;i<hi;i++)if(Double.isFinite(a[i]))b[n++]=a[i];if(n==0)return Double.NaN;Arrays.sort(b,0,n);return (b[(n-1)/2]+b[n/2])/2.;}
 static double probability(double[] x,double[] w,double bias){if(x.length!=DIM||w.length!=DIM||!Double.isFinite(bias))throw new IllegalArgumentException("model dimension");double v=bias;for(int i=0;i<DIM;i++){if(!Double.isFinite(w[i])||!Double.isFinite(x[i]))throw new IllegalArgumentException("model nonfinite");v+=x[i]*w[i];}return v>=0?1/(1+Math.exp(-v)):Math.exp(v)/(1+Math.exp(v));}
 // Training bridge: PCM length int32 BE, followed by signed int16 BE samples.
 public static void main(String[] args)throws Exception{
  try(DataInputStream in=new DataInputStream(new BufferedInputStream(new FileInputStream(args[0])));PrintWriter out=new PrintWriter(new BufferedWriter(new FileWriter(args[1])))){
   while(true){int n;try{n=in.readInt();}catch(EOFException e){break;}if(n<2880||n>32000)throw new IOException("word length");short[] x=new short[n];for(int i=0;i<n;i++)x[i]=in.readShort();try{double[] f=extract(x);for(int i=0;i<f.length;i++){if(i>0)out.print(",");out.print(f[i]);}out.println();}catch(IllegalArgumentException e){out.println("SKIP");}}
  }
 }
}
