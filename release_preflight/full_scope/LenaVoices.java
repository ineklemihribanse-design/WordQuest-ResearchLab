package wordquest.speech.acousticlab;
/** Stable UI indices; preserve legacy Nicole=0, Emma=1. */
public final class LenaVoices {
    private static final int[] IDS={6,21,0,1,2,3,4,5,7,8,9,10,11,12,13,14,15,16,17,18,19,20,22,23,24,25,26,27};
    private static final String[] NAMES={"Alloy","Aoede","Bella","Heart","Jessica","Kore","Nicole","Nova","River","Sarah","Sky","Adam","Echo","Eric","Fenrir","Liam","Michael","Onyx","Puck","Santa","Alice","Emma","Isabella","Lily","Daniel","Fable","George","Lewis"};
    private LenaVoices(){}
    public static int count(){return IDS.length;}
    public static boolean valid(int index){return index>=0&&index<count();}
    public static int sid(int index){if(!valid(index))throw new IllegalArgumentException("Geçersiz ses");return IDS[index];}
    public static int accent(int index){return sid(index)<20?0:1;}
    public static String name(int index){return NAMES[sid(index)];}
    public static String label(int index){int sid=sid(index);return name(index)+" • "+(accent(index)==0?"US":"UK")+" • "+((sid<11||(sid>=20&&sid<24))?"Kadın":"Erkek");}
    public static String[] labels(){String[] out=new String[count()];for(int i=0;i<out.length;i++)out[i]=label(i);return out;}
}
