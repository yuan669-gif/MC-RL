// Offline vanilla 1.11.2 terrain, using the class names in the bundled MCP
// mcp-notch.srg. No server, client, player, training or evaluation environment.
import java.util.*;
import java.io.*;
import java.util.zip.GZIPOutputStream;

public class Atlas extends ajs {
    final class Chunks implements auj {
        final HashMap<Long,auo> cache = new HashMap<>();
        final avx generator;
        Chunks() {generator = new avx(Atlas.this, O(), true, "{}");}
        long key(int x,int z){return ((long)x<<32) | (z & 0xffffffffL);}
        public auo a(int x,int z){return cache.get(key(x,z));}
        public auo c(int x,int z){
            auo chunk=a(x,z);
            if(chunk==null){
                chunk=generator.a(x,z);
                cache.put(key(x,z),chunk);
            }
            return chunk;
        }
        public boolean d(){return false;}
        public boolean e(int x,int z){return a(x,z)!=null;}
        public String f(){return "offline";}
    }
    protected auj n(){return new Chunks();}
    protected boolean a(int x,int z,boolean allowEmpty){return v!=null && v.a(x,z)!=null;}
    Atlas(long seed) {
        super(null, new bbv(new ajv(seed,ajq.b,true,false,ajx.b),"offline"), new avi(), new ou(), false);
        z = new bce(null);
        s.a(this);
        v=n();
    }
    void export(int seed, int x0, int z0, int radius) throws IOException {
        Chunks chunks=(Chunks)v;
        int x1=(x0-radius-8)>>4, x2=(x0+radius-8)>>4;
        int z1=(z0-radius-8)>>4, z2=(z0+radius-8)>>4;
        for(int x=x1-1;x<=x2+2;x++)for(int z=z1-1;z<=z2+2;z++)chunks.c(x,z);
        for(int x=x1;x<=x2;x++)for(int z=z1;z<=z2;z++)chunks.generator.b(x,z);
        int ores=0;
        try(DataOutputStream out=new DataOutputStream(new BufferedOutputStream(
                new GZIPOutputStream(new FileOutputStream("terrain-"+seed+".gz"))))){
            out.writeInt(x0);out.writeInt(z0);out.writeInt(radius);
            for(int x=x0-radius;x<=x0+radius;x++)for(int zz=z0-radius;zz<=z0+radius;zz++){
                auo chunk=chunks.c(x>>4,zz>>4);
                for(int y=0;y<128;y++){
                    int block=alu.a(chunk.a(x&15,y,zz&15).v());
                    if(block==16)ores++;
                    out.writeByte(block);
                }
            }
        }
        System.err.println("seed="+seed+" coal="+ores);
    }
    public static void main(String[] args) throws Exception {
        kt.c();
        for(int i=0;i<args.length;i+=3){
            int seed=Integer.parseInt(args[i]);
            new Atlas(seed).export(seed,Integer.parseInt(args[i+1]),Integer.parseInt(args[i+2]),24);
        }
    }
}
