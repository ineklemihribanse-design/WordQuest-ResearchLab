package com.kelimebulmacasi.a1
fun main() {
    val drafts=listOf("", " ", "x", "x ", "a\nb", "şğ", "😀", "\tfirst\n")
    val spoken=listOf("", "  ", "hello", "  hello  ", "şğ", "😀", "a\nb", "\t")
    var n=0
    for(d in drafts) for(s in spoken) for(limit in -1..16) {
        val actual=wqAppendLenaVoiceDraft(d,s,limit)
        val words=s.trim()
        val expected=if(words.isEmpty()) null else (if(d.isBlank()) words else d.trimEnd()+"\n"+words).let{if(it.length>limit)null else it}
        check(actual==expected)
        n++
    }
    println("DRAFT_AUDIT_PASS=$n")
}
