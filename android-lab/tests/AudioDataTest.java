package com.wordquest.speechlab.research;
import java.io.*;
import java.util.*;
public final class AudioDataTest {
 static void check(boolean v){if(!v)throw new AssertionError();}
 public static void main(String[] args)throws Exception{
  short[] x=new short[16000];for(int i=0;i<x.length;i++)x[i]=(short)(20000*Math.sin(i*.1));
  byte[] b=AudioData.wav(x);check(Arrays.equals(x,AudioData.readWav(new ByteArrayInputStream(b))));
  check(AudioData.rms(x)>.3&&AudioData.rms(x)<.6);check(AudioData.clipped(x)==0);
  float[] n=AudioData.normalized(x);double m=0,v=0;for(float f:n){check(Float.isFinite(f));m+=f;v+=f*f;}check(Math.abs(m/n.length)<.001&&Math.abs(v/n.length-1)<.001);
  check(AudioData.clipped(new short[]{32767,-32768,0})==2./3);
  for(byte[] bad:new byte[][]{new byte[0],Arrays.copyOf(b,40),Arrays.copyOf(b,b.length-1)}){try{AudioData.readWav(new ByteArrayInputStream(bad));throw new AssertionError("accepted truncated WAV");}catch(IOException good){}}
  System.out.println("AUDIO_DATA_TESTS_PASSED");
 }
}
