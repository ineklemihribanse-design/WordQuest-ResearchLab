package com.wordquest.speechlab.research;
import java.nio.charset.StandardCharsets;
import java.util.*;
/** Fixed byte n-gram hashing; no vocabulary, raw training text or Python runtime. */
final class LanguageCore {
 static final int DIM=8192;
 static float[] vector(String text){
  byte[] raw=text.getBytes(StandardCharsets.UTF_8);int n=Math.min(raw.length,2048);byte[] a=new byte[n+2];a[0]=32;int len=1;
  for(int i=0;i<n;i++){int c=raw[i]&255;if(c>=65&&c<=90)c+=32;if(c==9||c==10||c==13)c=32;if(c==32&&a[len-1]==32)continue;a[len++]=(byte)c;}
  if(a[len-1]!=32)a[len++]=32;
  float[] x=new float[DIM];for(int k=2;k<=5;k++)for(int i=0;i+k<=len;i++){int h=0x811c9dc5;for(int j=i;j<i+k;j++){h^=a[j]&255;h*=0x01000193;}x[h&(DIM-1)]++;}
  double sum=0;for(int i=0;i<DIM;i++){if(x[i]>0)x[i]=(float)(1+Math.log(x[i]));sum+=x[i]*x[i];}double norm=Math.sqrt(sum);if(norm>0)for(int i=0;i<DIM;i++)x[i]/=(float)norm;return x;
 }
 static double sigmoid(double z){return z>=0?1/(1+Math.exp(-z)):Math.exp(z)/(1+Math.exp(z));}
 static double[] scores(float[] x,float[][] w,float[] b,boolean multiclass){
  if(x.length!=DIM||w.length!=b.length||w.length==0)throw new IllegalArgumentException("model shape");double[] z=new double[b.length];double total=0;
  for(int k=0;k<w.length;k++){if(w[k].length!=DIM||!Float.isFinite(b[k]))throw new IllegalArgumentException("model shape");double v=b[k];for(int i=0;i<DIM;i++){if(!Float.isFinite(w[k][i]))throw new IllegalArgumentException("weight");v+=(double)w[k][i]*x[i];}z[k]=sigmoid(v);total+=z[k];}
  if(multiclass){if(!(total>0))throw new IllegalArgumentException("score total");for(int k=0;k<z.length;k++)z[k]/=total;}
  return z;
 }
}
