//! Research-only AEC3 processor for a single matched scenario, 16 kHz float PCM.
use std::io::{self, Read, Write};
use sonora::{AudioProcessing, Config, StreamConfig};
use sonora::config::EchoCanceller;
fn main() {
    let mut bytes=Vec::new();
    io::stdin().read_to_end(&mut bytes).unwrap();
    assert!(bytes.len()>0 && bytes.len()<=8*16000*10 && bytes.len()% (8*160)==0);
    let all:Vec<f32>=bytes.chunks_exact(4).map(|b|f32::from_le_bytes(b.try_into().unwrap())).collect();
    assert!(all.iter().all(|v|v.is_finite()&&v.abs()<=1.0));
    let n=all.len()/2;
    let (far,near)=all.split_at(n);
    let config=Config{echo_canceller:Some(EchoCanceller::default()),..Default::default()};
    let mut apm=AudioProcessing::builder().config(config)
        .capture_config(StreamConfig::new(16000,1))
        .render_config(StreamConfig::new(16000,1)).build();
    let mut output=io::BufWriter::new(io::stdout().lock());
    let mut a=[0.0f32;160];let mut b=[0.0f32;160];
    for (f,m) in far.chunks_exact(160).zip(near.chunks_exact(160)) {
        apm.process_render_f32(&[f],&mut [&mut a]).unwrap();
        apm.process_capture_f32(&[m],&mut [&mut b]).unwrap();
        for x in b {assert!(x.is_finite());output.write_all(&x.to_le_bytes()).unwrap();}
    }
    output.flush().unwrap();
}
