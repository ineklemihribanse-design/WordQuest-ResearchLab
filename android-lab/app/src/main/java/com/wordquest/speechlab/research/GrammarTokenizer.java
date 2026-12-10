package com.wordquest.speechlab.research;
import java.util.*;
import java.util.regex.*;
/** RoBERTa ByteLevel BPE for explicitly limited ASCII English. Reject other scripts. */
final class GrammarTokenizer {
 static final Pattern PRE=Pattern.compile("'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\\sA-Za-z0-9]+|\\s+(?!\\S)|\\s+");
 final Map<String,Integer> vocab,merges;
 static final char[] BYTE=new char[256];
 static {int n=256;for(int i=0;i<256;i++)BYTE[i]=(char)(((i>=33&&i<=126)||(i>=161&&i<=172)||(i>=174))?i:n++);}
 GrammarTokenizer(Map<String,Integer> v,Map<String,Integer> m){vocab=v;merges=m;if(v.size()!=50265||m.size()!=50000||!Objects.equals(v.get("<s>"),0)||!Objects.equals(v.get("</s>"),2)||!Objects.equals(v.get("<pad>"),1))throw new IllegalArgumentException("tokenizer contract");}
 static String normalized(String s){if(s.length()>500)throw new IllegalArgumentException("text too long");for(int i=0;i<s.length();i++){char c=s.charAt(i);if((c<32&&c!='\t'&&c!='\r'&&c!='\n')||c>126)throw new IllegalArgumentException("ASCII English only");}s=s.toLowerCase(Locale.ROOT).trim();if(s.isEmpty())throw new IllegalArgumentException("empty text");if(s.contains("<s>")||s.contains("</s>")||s.contains("<pad>")||s.contains("<unk>")||s.contains("<mask>"))throw new IllegalArgumentException("special token literal unsupported");return s;}
 int[] encode(String raw){String s=normalized(raw);Matcher mt=PRE.matcher(s);ArrayList<Integer> ids=new ArrayList<>();ids.add(0);int at=0;
  while(mt.find()){if(mt.start()!=at)throw new IllegalArgumentException("pretokenization gap");at=mt.end();String piece=mt.group();ArrayList<String> q=new ArrayList<>();for(int i=0;i<piece.length();i++)q.add(String.valueOf(BYTE[piece.charAt(i)]));
   while(q.size()>1){int best=Integer.MAX_VALUE;String left=null,right=null;for(int i=0;i<q.size()-1;i++){Integer rank=merges.get(q.get(i)+" "+q.get(i+1));if(rank!=null&&rank<best){best=rank;left=q.get(i);right=q.get(i+1);}}if(left==null)break;ArrayList<String> next=new ArrayList<>();for(int i=0;i<q.size();i++){if(i+1<q.size()&&q.get(i).equals(left)&&q.get(i+1).equals(right)){next.add(left+right);i++;}else next.add(q.get(i));}q=next;}
   for(String tok:q){Integer id=vocab.get(tok);if(id==null||id<0||id>=50265)throw new IllegalArgumentException("unrecognized token");ids.add(id);if(ids.size()>=96)throw new IllegalArgumentException("maximum 96 tokens including special tokens");}
  }
  if(at!=s.length())throw new IllegalArgumentException("pretokenization incomplete");ids.add(2);return ids.stream().mapToInt(Integer::intValue).toArray();
 }
}
