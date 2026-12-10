package com.wordquest.speechlab.research;
import java.io.*;
import java.util.*;
import java.nio.charset.StandardCharsets;
public final class LanguageCoreTest {
 public static void main(String[] args)throws Exception{
  if(args.length==0){float[] a=LanguageCore.vector("Hello!"),b=LanguageCore.vector("HELLO!");if(!Arrays.equals(a,b))throw new AssertionError();double n=0;for(float v:a)n+=v*v;if(Math.abs(n-1)>1e-5)throw new AssertionError();System.out.println("LANGUAGE_FRONTEND_SELFTEST_OK");return;}
  try(BufferedReader r=new BufferedReader(new InputStreamReader(new FileInputStream(args[0]),StandardCharsets.UTF_8));PrintWriter w=new PrintWriter(new FileWriter(args[1]))){String line;while((line=r.readLine())!=null){String s=new String(Base64.getDecoder().decode(line),StandardCharsets.UTF_8);float[] x=LanguageCore.vector(s);StringBuilder z=new StringBuilder();for(int i=0;i<x.length;i++)if(x[i]!=0){if(z.length()>0)z.append(',');z.append(i).append(':').append(x[i]);}w.println(z);}}
 }
}
