package com.wordquest.speechlab.research;
import java.io.*;
import java.nio.*;
import java.util.*;
final class AudioData {
 static final int RATE=16000, MAX=RATE*30;
 static short[] readWav(InputStream input) throws IOException {
  ByteArrayOutputStream buf=new ByteArrayOutputStream(); byte[] tmp=new byte[8192]; int n;
  while((n=input.read(tmp))!=-1){if(buf.size()+n>12*1024*1024)throw new IOException("WAV 12 MB sınırını aşıyor");buf.write(tmp,0,n);}
  ByteBuffer b=ByteBuffer.wrap(buf.toByteArray()).order(ByteOrder.LITTLE_ENDIAN);
  if(b.remaining()<44||b.getInt()!=0x46464952)throw new IOException("RIFF/WAV gerekli");b.getInt();if(b.getInt()!=0x45564157)throw new IOException("WAVE gerekli");
  int rate=0,ch=0,bits=0,format=0;byte[] pcm=null;
  while(b.remaining()>=8){int id=b.getInt(),len=b.getInt();if(len<0||len>b.remaining())throw new IOException("Bozuk WAV");int end=b.position()+len;
   if(id==0x20746d66&&len>=16){format=b.getShort()&65535;ch=b.getShort()&65535;rate=b.getInt();b.getInt();b.getShort();bits=b.getShort()&65535;}
   if(id==0x61746164){pcm=new byte[len];b.get(pcm);}
   b.position(end);if((len&1)!=0){if(!b.hasRemaining())throw new IOException("WAV padding eksik");b.get();}
  }
  if(format!=1||bits!=16||(ch!=1&&ch!=2)||rate<8000||rate>96000||pcm==null||pcm.length%(ch*2)!=0)throw new IOException("16-bit PCM WAV, mono/stereo gerekli");
  int count=pcm.length/(ch*2);if(count<rate/10||count>(long)rate*30)throw new IOException("0,1–30 saniye aralığı gerekli");
  ByteBuffer p=ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN);short[] mono=new short[count];for(int i=0;i<count;i++){int x=p.getShort();if(ch==2)x=(x+(int)p.getShort())/2;mono[i]=(short)x;}
  int out=(int)((long)count*RATE/rate);short[] result=new short[out];
  for(int i=0;i<out;i++){double t=(double)i*rate/RATE;int j=(int)t;int k=Math.min(j+1,count-1);result[i]=(short)Math.round(mono[j]*(1-(t-j))+mono[k]*(t-j));}
  return result;
 }
 static byte[] wav(short[] s){ByteBuffer b=ByteBuffer.allocate(44+s.length*2).order(ByteOrder.LITTLE_ENDIAN);b.putInt(0x46464952).putInt(36+s.length*2).putInt(0x45564157).putInt(0x20746d66).putInt(16).putShort((short)1).putShort((short)1).putInt(RATE).putInt(RATE*2).putShort((short)2).putShort((short)16).putInt(0x61746164).putInt(s.length*2);for(short x:s)b.putShort(x);return b.array();}
 static double rms(short[] x){double z=0;for(short s:x)z+=(double)s*s;return Math.sqrt(z/Math.max(1,x.length))/32768;}
 static double clipped(short[] x){int z=0;for(short s:x)if(Math.abs((int)s)>=32760)z++;return (double)z/Math.max(1,x.length);}
 static float[] normalized(short[] x){double m=0,v=0;for(short s:x)m+=s/32768.;m/=x.length;for(short s:x){double a=s/32768.-m;v+=a*a;}double sd=Math.sqrt(v/x.length+1e-7);float[] y=new float[x.length];for(int i=0;i<x.length;i++)y[i]=(float)((x[i]/32768.-m)/sd);return y;}
}
