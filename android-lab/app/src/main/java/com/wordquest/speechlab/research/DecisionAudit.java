package com.wordquest.speechlab.research;
import org.json.*;
import java.util.*;
final class DecisionAudit {
 static JSONObject audit(float[][] logits,String[] names,int blank,String reference)throws JSONException {
  JSONObject r=new JSONObject().put("tier","D0").put("release_approved",false).put("action","abstain").put("scope","reference-constrained CTC evidence; not trained DecisionLab, calibrated diagnosis or verified boundaries");
  if(blank<0)return r.put("available",false).put("reason","frame classifier has no CTC blank or segmentation");
  if(reference==null||reference.trim().isEmpty())return r.put("available",false).put("reason","explicit ARPAbet reference missing");
  try{
   String[] words=reference.trim().toUpperCase(Locale.US).split("\\s+");if(words.length>100)throw new IllegalArgumentException("reference too long");
   Map<String,Integer> ids=new HashMap<>();for(int i=0;i<names.length;i++)ids.put(names[i],i);
   int[] ref=new int[words.length];for(int i=0;i<words.length;i++){String p=words[i].replaceFirst("[012]$","");Integer id=ids.get(p);if(id==null||!DecisionCore.INVENTORY.contains(p))throw new IllegalArgumentException("unknown reference phone: "+p);ref[i]=id;}
   JSONArray rows=new JSONArray();for(DecisionCore.Row q:DecisionCore.inspect(logits,names,blank,ref)){String c=names[q.canonical],a=names[q.alternative];boolean focus=(c.equals("AE")&&a.equals("EH"))||(c.equals("EH")&&a.equals("AE"))||(c.equals("D")&&a.equals("T"))||(c.equals("T")&&a.equals("D"))||(c.equals("IH")&&a.equals("IY"))||(c.equals("IY")&&a.equals("IH"))||(c.equals("TH")&&a.equals("T"))||(c.equals("T")&&a.equals("TH"));rows.put(new JSONObject().put("position",q.position).put("expected",c).put("masked_top_candidate",a).put("canonical_rank",q.unmaskedRank).put("frame_lo",q.lo).put("frame_hi_exclusive",q.hi).put("canonical_posterior",q.canonicalMass).put("candidate_posterior",q.alternativeMass).put("other_phone_mass",q.otherPhoneMass).put("blank_mass",q.blankMass).put("log_margin",q.logMargin).put("focus_pair",focus));}
   return r.put("available",true).put("reference",reference).put("rows",rows).put("covered",rows.length()).put("requested",ref.length).put("reason","no independently approved threshold/model");
  }catch(IllegalArgumentException e){return r.put("available",false).put("reason",e.getMessage());}
 }
}
