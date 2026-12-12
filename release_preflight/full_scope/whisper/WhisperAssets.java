package wordquest.speech.acousticlab;
import java.io.*;
import java.net.URL;
import java.security.MessageDigest;
import java.util.function.BooleanSupplier;
import javax.net.ssl.HttpsURLConnection;

public final class WhisperAssets {
    private WhisperAssets(){}
    private static final String BASE="https://huggingface.co/csukuangfj/sherpa-onnx-whisper-base.en/resolve/82b7b722c6c5a1a0da4b448bcd07de13be0a3601/";
    public static final long TOTAL=160625768L;
    public static final String ENCODER="base.en-encoder.int8.onnx",DECODER="base.en-decoder.int8.onnx",TOKENS="base.en-tokens.txt";
    private static final String[] NAMES={ENCODER,DECODER,TOKENS};
    private static final long[] SIZES={29120400L,130669814L,835554L};
    private static final String[] HASHES={"c0b7c167681cd4477aa3f21eff56ed676dbb8ac086ef38aca3788aa8fba0488e","b6af17af3312f98aeefdf02a3869db4b50e1efdd32c054498705b2c61184c837","306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930"};
    public static boolean present(File root){for(int i=0;i<NAMES.length;i++){File f=new File(root,NAMES[i]);if(!f.isFile()||f.length()!=SIZES[i])return false;}return true;}
    private static boolean valid(File f,int i,BooleanSupplier stop)throws Exception{
        if(!f.isFile()||f.length()!=SIZES[i])return false;
        MessageDigest d=MessageDigest.getInstance("SHA-256");
        try(InputStream in=new FileInputStream(f)){byte[] buf=new byte[65536];for(int n;(n=in.read(buf))!=-1;){if(stop.getAsBoolean())throw new InterruptedIOException("Durduruldu");d.update(buf,0,n);}}
        return HASHES[i].equals(ModelIntegrity.hex(d.digest()));
    }
    public static void verify(File root,BooleanSupplier stop)throws Exception{
        for(int i=0;i<NAMES.length;i++)if(!valid(new File(root,NAMES[i]),i,stop))throw new IOException("Whisper dosyası eksik veya bozuk: "+NAMES[i]);
    }
    public static void install(File root,BooleanSupplier stop,ModelIntegrity.Progress progress)throws Exception{
        if(!root.isDirectory()&&!root.mkdirs())throw new IOException("Model klasörü oluşturulamadı");
        long done=0;
        for(int i=0;i<NAMES.length;i++){
            if(stop.getAsBoolean())throw new InterruptedIOException("Durduruldu");
            File dest=new File(root,NAMES[i]),temp=new File(root,NAMES[i]+".part");
            if(!valid(dest,i,stop)){
                if(root.getUsableSpace()<SIZES[i]+32000000L)throw new IOException("Yeterli depolama alanı yok");
                HttpsURLConnection c=(HttpsURLConnection)new URL(BASE+NAMES[i]).openConnection();
                c.setConnectTimeout(20000);c.setReadTimeout(30000);c.setRequestProperty("Accept-Encoding","identity");
                try{
                    if(c.getResponseCode()!=200)throw new IOException("HTTP "+c.getResponseCode());
                    final long base=done;final long[] next={0};
                    try(InputStream in=c.getInputStream();FileOutputStream out=new FileOutputStream(temp)){ModelIntegrity.copy(in,out,SIZES[i],HASHES[i],stop,n->{if(n>=next[0]){progress.bytes(base+n);next[0]=n+2000000;}});out.getFD().sync();}
                    if(!temp.renameTo(dest))throw new IOException("Doğrulanmış dosya kaydedilemedi");
                }finally{c.disconnect();temp.delete();}
            }
            done+=SIZES[i];progress.bytes(done);
        }
    }
}
