//! Diagnostic consumer, not an agent. The default path never downloads pixels.
use anyhow::{Context, Result, ensure};
use capture_hip::ImportedFrame;
use cubecl_hip_sys::{hipSetDevice, hipMalloc, hipFree, hipMemcpy, hipMemcpyKind_hipMemcpyDeviceToHost};
use serde_json::Value;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::{ffi::c_void, io::{BufRead, BufReader, Write}, net::{TcpListener,TcpStream}, process::{Command,Child}, ptr::null_mut, thread, time::{Duration,Instant}};

struct Allocation(*mut c_void);
impl Drop for Allocation { fn drop(&mut self) { unsafe { hipFree(self.0); } } }
struct Launcher(Child);
impl Drop for Launcher {
    fn drop(&mut self) {
        // Closing the TCP connection lets the receiver and launcher exit normally.
        let deadline = Instant::now()+Duration::from_secs(15);
        while Instant::now()<deadline {
            if self.0.try_wait().ok().flatten().is_some() { return; }
            thread::sleep(Duration::from_millis(100));
        }
        let _=self.0.kill();
        let _=self.0.wait();
    }
}
fn read(reader: &mut BufReader<TcpStream>) -> Result<Value> {
    let mut line=String::new();
    ensure!(reader.read_line(&mut line)? > 0, "capture receiver disconnected");
    Ok(serde_json::from_str(&line)?)
}
fn request(reader: &mut BufReader<TcpStream>, command: &str) -> Result<Value> {
    writeln!(reader.get_mut(), "{command}")?;
    reader.get_mut().flush()?;
    read(reader)
}
fn number(v: &Value, key: &str) -> Result<u64> { v[key].as_u64().with_context(||format!("missing {key}")) }
fn main() -> Result<()> {
    let mut args=std::env::args().skip(1);
    let launcher=args.next().context("missing launcher path")?;
    let game=args.next().context("missing hl.exe path")?;
    let count: usize=args.next().context("missing frame count")?.parse()?;
    let verify=match args.next().as_deref(){None=>false,Some("--verify-pixels")=>true,_=>anyhow::bail!("unknown option")};
    ensure!(args.next().is_none() && count>0, "invalid smoke arguments");
    ensure!(unsafe { hipSetDevice(0) }==0, "cannot select HIP device 0");
    let listener=TcpListener::bind(("127.0.0.1",0))?;
    listener.set_nonblocking(true)?;
    let mut command=Command::new(launcher);
    command.arg(game).arg("--hip")
        .env("CS16_CAPTURE_PORT",listener.local_addr()?.port().to_string())
        .env("CS16_CAPTURE_BACKGROUND","1").env("CS16_CAPTURE_KEEP_GAME_OPEN","0")
        .env_remove("CS16_CAPTURE_VERIFY_PIXELS");
    if verify { command.env("CS16_CAPTURE_VERIFY_PIXELS","1"); }
    let mut child=Launcher(command.spawn()?);
    let deadline=Instant::now()+Duration::from_secs(120);
    let stream=loop {
        match listener.accept() {
            Ok((s,_))=>break s,
            Err(e) if e.kind()==std::io::ErrorKind::WouldBlock=>{
                ensure!(child.0.try_wait()?.is_none(),"launcher exited before receiver connected");
                ensure!(Instant::now()<deadline,"receiver connection timed out");
                thread::sleep(Duration::from_millis(100));
            },
            Err(e)=>return Err(e.into())
        }
    };
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(180)))?;
    stream.set_write_timeout(Some(Duration::from_secs(15)))?;
    stream.set_nodelay(true)?;
    let mut reader=BufReader::new(stream);
    let ready=read(&mut reader)?;
    ensure!(ready["ready"]==true && ready["format"]=="BGRA8","invalid ready response");
    let bytes=usize::try_from(number(&ready,"hip_bytes")?)?;
    ensure!(bytes==usize::try_from(number(&ready,"width")?*number(&ready,"height")?*4)?,"invalid frame length");
    let imported=ImportedFrame::import(u32::try_from(number(&ready,"hip_pid")?)?,usize::try_from(number(&ready,"hip_handle")?)?,number(&ready,"hip_size")?,u32::try_from(number(&ready,"hip_type")?)?)?;
    let mut ptr=null_mut();
    ensure!(unsafe { hipMalloc(&mut ptr,bytes) }==0 && !ptr.is_null(),"HIP destination allocation failed");
    let destination=Allocation(ptr);
    let initial=request(&mut reader,"STATE HEADRESET 1")?;
    ensure!(initial["state"]["ms"]==0,"reset failed");
    let mut last_sequence=0;
    let mut host_pixel_bytes: u64=0;
    let mut reference_bgra_hash=None;
    let started=Instant::now();
    for index in 0..count {
        let mut reply=request(&mut reader,if index==0 {"FRAME"}else{"STEP 0"})?;
        if reply.get("hip_sequence").is_none() {
            ensure!(reply["state"]["ms"].as_i64().is_some_and(|v|v>=3200),"missing frame before terminal");
            let reset=request(&mut reader,"STATE HEADRESET 1")?;
            ensure!(reset["state"]["ms"]==0,"reset failed");
            reply=request(&mut reader,"FRAME")?;
        }
        let seq=number(&reply,"hip_sequence")?;
        ensure!(seq>last_sequence && reply["frame_bytes"]==0,"stale frame or unexpected CPU payload");
        unsafe { imported.copy_to(destination.0,bytes)?; }
        last_sequence=seq;
        if verify && index==0 {
            let mut pixels=vec![0u8;bytes];
            ensure!(unsafe { hipMemcpy(pixels.as_mut_ptr().cast(),destination.0,bytes,hipMemcpyKind_hipMemcpyDeviceToHost) }==0,"diagnostic readback failed");
            ensure!(pixels.chunks_exact(4).all(|p|p[3]==255),"invalid BGRA alpha");
            ensure!(pixels.chunks_exact(4).any(|p|p[..3].iter().any(|&v|v!=0)),"frame is black");
            let mut hash=DefaultHasher::new();
            pixels.as_slice().hash(&mut hash);
            let reference=number(&reply,"reference_bgra_hash")?;
            ensure!(hash.finish()==reference,"HIP BGRA8 differs from the V1 D3D12 readback");
            reference_bgra_hash=Some(format!("{reference:016x}"));
            // One full readback in D3D12 and another in HIP.
            host_pixel_bytes=2*u64::try_from(bytes)?;
        }
    }
    drop(destination);
    imported.close()?;
    ensure!(request(&mut reader,"QUIT")?["ok"]==true,"quit not acknowledged");
    println!("{}",serde_json::json!({"frames":count,"seconds":started.elapsed().as_secs_f64(),"last_sequence":last_sequence,"host_pixel_bytes":host_pixel_bytes,"verified_pixels":verify,"reference_bgra_hash":reference_bgra_hash,"frame_transport":"d3d12_hip_d2d"}));
    Ok(())
}
