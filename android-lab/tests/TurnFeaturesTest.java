package com.wordquest.speechlab.research;
import java.io.*;
public class TurnFeaturesTest {
 public static void main(String[] args)throws Exception{
  File root=new File(args[0]);float[] mel=TurnFeatures.readFloats(new FileInputStream(args[1]),201*80),gold=TurnFeatures.readFloats(new FileInputStream(new File(root,"expected.f32")),80*800);
  short[] pcm;try(DataInputStream in=new DataInputStream(new FileInputStream(new File(root,"pcm.i16")))){pcm=new short[27017];for(int i=0;i<pcm.length;i++)pcm[i]=Short.reverseBytes(in.readShort());if(in.read()!=-1)throw new IOException("fixture length");}
  float[] actual=TurnFeatures.extract(pcm,mel);double max=0,mean=0;for(int i=0;i<actual.length;i++){double d=Math.abs(actual[i]-gold[i]);max=Math.max(max,d);mean+=d/actual.length;}
  System.out.println("SMART_TURN_FRONTEND_PARITY max="+max+" mean="+mean);
  if(max>.025||mean>.002)throw new AssertionError("Whisper frontend parity failed");
 }
}
