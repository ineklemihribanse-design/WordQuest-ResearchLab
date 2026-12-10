package com.wordquest.speechlab.research;
import java.io.*;
import java.nio.*;
/** Whisper 8 s log-Mel frontend, matched against the pinned Python extractor. */
final class TurnFeatures {
 static final int N=128000,FFT=400,HOP=160,F=800,M=80,K=201;
 static float[] readFloats(InputStream in,int count)throws IOException{
  try(DataInputStream d=new DataInputStream(new BufferedInputStream(in))){float[] a=new float[count];for(int i=0;i<count;i++){a[i]=Float.intBitsToFloat(Integer.reverseBytes(d.readInt()));if(!Float.isFinite(a[i]))throw new IOException("nonfinite asset");}if(d.read()!=-1)throw new IOException("asset length");return a;}
 }
 static float[] extract(short[] pcm,float[] mel){
  if(pcm.length<1600||mel.length!=K*M)throw new IllegalArgumentException("input");
  double[] x=new double[N];int n=Math.min(N,pcm.length);for(int i=0;i<n;i++)x[N-n+i]=pcm[pcm.length-n+i]/32768.0;
  double mean=0;for(double v:x)mean+=v;mean/=N;double variance=0;for(double v:x)variance+=(v-mean)*(v-mean);double scale=Math.sqrt(variance/N+1e-7);for(int i=0;i<N;i++)x[i]=(x[i]-mean)/scale;
  double[][] cs=new double[K][FFT],sn=new double[K][FFT];
  for(int k=0;k<K;k++)for(int j=0;j<FFT;j++){double win=.5-.5*Math.cos(2*Math.PI*j/FFT),angle=2*Math.PI*k*j/FFT;cs[k][j]=win*Math.cos(angle);sn[k][j]=win*Math.sin(angle);}
  float[] result=new float[M*F];double[] frame=new double[FFT],power=new double[K];float max=-Float.MAX_VALUE;
  for(int t=0;t<F;t++){
   for(int j=0;j<FFT;j++){int p=t*HOP+j-FFT/2;if(p<0)p=-p;else if(p>=N)p=2*N-2-p;frame[j]=x[p];}
   for(int k=0;k<K;k++){double re=0,im=0;for(int j=0;j<FFT;j++){re+=frame[j]*cs[k][j];im+=frame[j]*sn[k][j];}power[k]=re*re+im*im;}
   for(int m=0;m<M;m++){double sum=0;for(int k=0;k<K;k++)sum+=power[k]*mel[k*M+m];float v=(float)Math.log10(Math.max(1e-10,sum));result[m*F+t]=v;max=Math.max(max,v);}
  }
  for(int i=0;i<result.length;i++)result[i]=(Math.max(result[i],max-8)+4)/4;
  return result;
 }
}
