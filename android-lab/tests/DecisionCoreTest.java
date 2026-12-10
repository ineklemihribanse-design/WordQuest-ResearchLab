package com.wordquest.speechlab.research;
import java.util.*;
public final class DecisionCoreTest {
 static void check(boolean x){if(!x)throw new AssertionError("DecisionCore test");}
 static float[][] matrix(int[] top){float[][] x=new float[top.length][40];for(int i=0;i<x.length;i++){Arrays.fill(x[i],-8);x[i][top[i]]=8;}return x;}
 public static void main(String[] args){
  String[] names=Arrays.copyOf(DecisionCore.PHONES,40);names[39]="[PAD]";int ae=Arrays.asList(names).indexOf("AE"),eh=Arrays.asList(names).indexOf("EH"),d=Arrays.asList(names).indexOf("D");
  List<DecisionCore.Row> rows=DecisionCore.inspect(matrix(new int[]{39,ae,ae,39,d,d,39}),names,39,new int[]{ae,d});check(rows.size()==2&&rows.get(0).canonicalMass>.99&&rows.get(1).canonicalMass>.99&&rows.get(0).logMargin<0);
  rows=DecisionCore.inspect(matrix(new int[]{39,ae,39,ae,39}),names,39,new int[]{ae,ae});check(rows.size()==2&&rows.get(0).hi<=rows.get(1).lo);
  rows=DecisionCore.inspect(matrix(new int[]{eh,eh,eh}),names,39,new int[]{ae});check(rows.get(0).alternative==eh&&rows.get(0).unmaskedRank>1&&rows.get(0).logMargin>0);
  boolean reject=false;try{DecisionCore.inspect(matrix(new int[]{ae,ae}),names,39,new int[]{ae,ae});}catch(IllegalArgumentException e){reject=true;}check(reject);
  reject=false;try{DecisionCore.inspect(matrix(new int[]{ae}),names,-1,new int[]{ae});}catch(IllegalArgumentException e){reject=true;}check(reject);
  System.out.println("DECISION_D0_MATH_TESTS_OK");
 }
}
