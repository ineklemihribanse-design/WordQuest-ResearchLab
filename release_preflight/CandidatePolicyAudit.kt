package com.kelimebulmacasi.a1
import java.util.Locale
fun main() {
    val counts = linkedMapOf<String, Int>()
    fun expect(group: String, value: Boolean) { check(value) { "Failed $group after ${counts[group] ?: 0}" }; counts[group] = (counts[group] ?: 0) + 1 }
    val locales = listOf(Locale.UK, Locale("en","UK"), Locale("eng","GBR"), Locale.US, Locale("en","AU"), Locale.CANADA, Locale.FRANCE, Locale("en"), null)
    for ((i,l) in locales.withIndex()) {
        expect("regional_voice", ConversationVoicePolicy.matchesEnglish(l,true) == (i in 0..2))
        expect("regional_voice", ConversationVoicePolicy.matchesEnglish(l,false) == (i == 3))
    }
    for (installed in listOf(false,true)) for (network in listOf(false,true)) for (allowed in listOf(false,true))
        expect("consent", ConversationVoicePolicy.allowsVoice(installed,network,allowed) == (installed && (!network || allowed)))
    for (british in listOf(false,true)) for (requested in listOf("", "system", "manual"))
        expect("manual_selection", ConversationVoicePolicy.allowsSystemBritish(british,requested,"system") == (british && requested != "manual"))
    val gate = ConversationTtsInitGate()
    repeat(50) {
        val a=gate.begin(); val b=gate.begin()
        expect("init_callback", !gate.finish(a)); expect("init_callback", gate.finish(b)); expect("init_callback", !gate.finish(b))
        val c=gate.begin(); gate.invalidate(); expect("init_callback", !gate.finish(c))
    }
    val epoch=LenaRouteEpoch()
    repeat(50) { val before=epoch.snapshot(); expect("epoch",epoch.isCurrent(before)); epoch.invalidate(); expect("epoch",!epoch.isCurrent(before)); expect("epoch",epoch.isCurrent(epoch.snapshot())) }
    val pages=setOf("Home","Game","Folders","Settings","Arena")
    val pool=(pages+"Removed").toList()
    fun trails(n:Int): List<List<String>> = if(n==0) listOf(emptyList()) else trails(n-1).flatMap { t -> pool.map { t+it } }
    for(current in pages) for(fallback in pool) for(n in 0..3) for(trail in trails(n)) {
        val expected=trail.withIndex().filter { it.value in pages && it.value != current }.lastOrNull()
        val dest=wqBackDestination(current,trail,fallback,pages)
        val target=expected?.value ?: (if(fallback in pages && fallback!=current) fallback else "Home")
        val remaining=if(expected==null) emptyList() else trail.subList(0,expected.index)
        expect("back_navigation",dest.page==target && dest.trail==remaining)
    }
    for(saved in pool) expect("restored_route", wqRestoredPage(saved,pages)==(if(saved in pages)saved else "Home"))
    expect("initial_invite",wqAcceptInitialInvite(false)); expect("initial_invite",!wqAcceptInitialInvite(true))
    for(page in listOf("Menu","Join","Config","SignIn","Room","Tutor","History")) for(after in listOf("Join","Create","Other")) {
        val expected=when(page){"Menu","Join"->true;"Config","SignIn"->after=="Join";else->false}
        expect("arena_invite", wqConsumeArenaInviteOnBack(page,after)==expected)
    }
    counts.forEach{(k,v)->println("$k=$v")}; println("TOTAL_PASS=${counts.values.sum()}")
}
