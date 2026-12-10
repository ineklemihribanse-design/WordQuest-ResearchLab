package com.wordquest.speechlab.research;
import java.util.*;
final class VadCore {
 static final int FRAME=512,CONTEXT=64;
 static final class State {
  final float[] context=new float[CONTEXT];
  float[] input(short[] pcm,int start){
   if(start<0||start>=pcm.length)throw new IllegalArgumentException("frame");
   float[] x=new float[FRAME+CONTEXT];System.arraycopy(context,0,x,0,CONTEXT);
   for(int i=0;i<FRAME&&start+i<pcm.length;i++)x[CONTEXT+i]=pcm[start+i]/32768f;
   System.arraycopy(x,FRAME,context,0,CONTEXT);return x;
  }
 }
 // Offline hysteresis; not a live VAD or endpoint detector.
 static List<int[]> regions(float[] p,int samples){
  ArrayList<int[]> out=new ArrayList<>();int start=-1,low=-1;
  for(int i=0;i<p.length;i++){
   if(!Float.isFinite(p[i])||p[i]<0||p[i]>1)throw new IllegalArgumentException("probability");
   if(start<0){if(p[i]>=.5){start=i;low=-1;}}
   else if(p[i]<.35){if(low<0)low=i;if(i-low+1>=4){if(low-start>=3)out.add(new int[]{start*FRAME,Math.min(samples,low*FRAME)});start=-1;low=-1;}}
   else low=-1;
  }
  if(start>=0&&Math.min(samples,p.length*FRAME)-start*FRAME>=3*FRAME)out.add(new int[]{start*FRAME,samples});
  return out;
 }
}
