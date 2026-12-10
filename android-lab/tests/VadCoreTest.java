package com.wordquest.speechlab.research;
public final class VadCoreTest {
 public static void main(String[] args){
  short[] pcm=new short[520];for(int i=0;i<pcm.length;i++)pcm[i]=(short)i;
  VadCore.State s=new VadCore.State();float[] a=s.input(pcm,0),b=s.input(pcm,512);
  if(a[64]!=0||a[575]!=511/32768f||b[0]!=448/32768f||b[63]!=511/32768f||b[64]!=512/32768f||b[71]!=519/32768f||b[72]!=0)throw new AssertionError("context");
  float[] p={0,.6f,.6f,.6f,.2f,.2f,.2f,.2f,0};
  java.util.List<int[]> r=VadCore.regions(p,4608);if(r.size()!=1||r.get(0)[0]!=512||r.get(0)[1]!=2048)throw new AssertionError("hysteresis");
  System.out.println("VAD_CORE_SELFTEST_OK");
 }
}
