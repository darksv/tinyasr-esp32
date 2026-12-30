//! The C encoder on a PC, inside tinyasr in place of its own one.
//!
//! host check IMAGE                              every matrix unpacked and compared with IMAGE.crc
//! host calibrate IMAGE OUT.f32 PCM...           the largest activations over recordings (s16le, 16 kHz, mono)
//! host text IMAGE|original SECONDS PCM          the text, with pieces of at most SECONDS
//! host compare IMAGE SECONDS PCM                the text with both, and the difference of the encoder outputs
//! host modules IMAGE PCM                        the error of each module alone, starting from the original's state
//! host live IMAGE SECONDS PCM                    the text as on the board: its own features, VAD, pieces and decoder
//!                                               (environment BEHIND=chunks: a board that late)
//! host dump IMAGE PCM OUT                       features and encoder output of the first piece, for the test on the board
//! The model files are read from ../models.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

const CALIB: usize = 1 + 5 + 15 * 8;
const FAST: usize = 324 << 10;
const SLOW: usize = 64 << 20;

#[repr(C)]
struct Arena { p: *mut u8, size: usize, at: usize, peak: usize, top: usize }
#[repr(C)]
struct Encoder {
    dir: *const u8, entries: i32, hash: [u32; 560], fast: Arena, slow: Arena, calib: [f32; CALIB], block: i32, calibrate: i32,
    tanh: [f32; 1025], sigm: [f32; 1025], swoosh: [[i16; 4096]; 2], e8: [u8; 641], e16: [u16; 641], sig: [i8; 4096], kept: [usize; 38], keep: usize,
}
unsafe impl Send for Encoder {}
unsafe extern "C" {
    fn encoder_init(e: *mut Encoder, fast: *mut u8, nf: usize, slow: *mut u8, ns: usize) -> *const std::ffi::c_char;
    fn encoder_run(e: *mut Encoder, feats: *const f32, t: i32, out: *mut f32) -> i32;
    fn encoder_crc(e: *mut Encoder, i: i32, hash: *mut u32, crc: *mut u32) -> i32;
    fn live_run(x: *const i16, n: i32, longest: i32, out: *mut u8, size: i32) -> i32;
    static k_sums: u64;
    static k_saturated: u64;
    static mut k_wide: i32;
    static mut k_image_base: *const u8;
    static mut k_image_size: u32;
    static mut encoder_front: Option<unsafe extern "C" fn(i32, *mut i8, *mut i8, i32, i32, *const f32, f32)>;
    static mut encoder_trace: Option<unsafe extern "C" fn(*mut i16, i32, f32)>;
}

static ENC: OnceLock<Mutex<Box<Encoder>>> = OnceLock::new();
static SIGNAL: Mutex<Vec<(f64, f64, usize)>> = Mutex::new(Vec::new());
static DUMP: Mutex<Option<String>> = Mutex::new(None);
static COMPARE: AtomicU64 = AtomicU64::new(0);

/// Memory that stays, aligned to 64 bytes.
fn aligned(n: usize) -> *mut u8 {
    unsafe { std::alloc::alloc_zeroed(std::alloc::Layout::from_size_align(n, 64).unwrap()) }
}

fn load(path: &str) {
    let b = std::fs::read(path).expect("image");
    let p = aligned(b.len());
    unsafe {
        p.copy_from_nonoverlapping(b.as_ptr(), b.len());
        k_image_base = p;
        k_image_size = b.len() as u32;
        let mut e: Box<Encoder> = Box::new(std::mem::zeroed());
        let err = encoder_init(&mut *e, aligned(FAST), FAST, aligned(SLOW), SLOW);
        assert!(err.is_null(), "{:?}", std::ffi::CStr::from_ptr(err));
        ENC.set(Mutex::new(e)).ok().unwrap();
    }
}

fn hook(feats: &[f32], t: usize, original: &dyn Fn() -> (Vec<f32>, usize)) -> (Vec<f32>, usize) {
    let mut out = vec![0f32; (t / 4 + 2) * 512];
    let n = unsafe { encoder_run(&mut **ENC.get().unwrap().lock().unwrap(), feats.as_ptr(), t as i32, out.as_mut_ptr()) } as usize;
    assert!(n > 0, "the encoder ran out of memory for {t} feature rows");
    out.truncate(n * 512);
    if let Some(p) = DUMP.lock().unwrap().take() {
        let mut b: Vec<u8> = [t as i32, n as i32].iter().flat_map(|v| v.to_le_bytes()).collect();
        b.extend(feats[..t * 80].iter().chain(&out).flat_map(|v| v.to_le_bytes()));
        std::fs::write(p, b).unwrap();
    }
    if COMPARE.load(Relaxed) != 0 {
        let (r, rn) = original();
        assert_eq!(n, rn);
        let s: f64 = r.iter().map(|v| (*v as f64).powi(2)).sum();
        let d: f64 = r.iter().zip(&out).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        SIGNAL.lock().unwrap().push((s, d, t));
        if COMPARE.load(Relaxed) == 2 { return (r, rn); }
    }
    (out, n)
}

/// Per place in a layer (0: front end): increment, error and state energy, summed over layers and pieces.
static MODULES: Mutex<Vec<[f64; 3]>> = Mutex::new(Vec::new());
static ORIGINAL: Mutex<(usize, Vec<Vec<f32>>)> = Mutex::new((0, Vec::new()));

/// Notes how far the state is from the original's, and puts the original's there.
unsafe extern "C" fn trace(x: *mut i16, n: i32, sx: f32) {
    let mut o = ORIGINAL.lock().unwrap();
    let i = o.0;
    o.0 += 1;
    let r = &o.1[i];
    assert_eq!(r.len(), n as usize, "state {i}");
    let x = unsafe { std::slice::from_raw_parts_mut(x, n as usize) };
    let sq = |i: &mut dyn Iterator<Item = f32>| i.map(|v| (v as f64).powi(2)).sum::<f64>();
    let before = (i > 1 && o.1[i - 1].len() == r.len()).then(|| &o.1[i - 1]);
    let m = [before.map_or(0.0, |b| sq(&mut r.iter().zip(b).map(|(a, b)| a - b))), sq(&mut r.iter().zip(&*x).map(|(a, b)| a - *b as f32 * sx)), sq(&mut r.iter().copied())];
    let mut all = MODULES.lock().unwrap();
    all.resize(151, [0.0; 3]);
    for (a, b) in all[i].iter_mut().zip(m) { *a += b; }
    for (x, r) in x.iter_mut().zip(r) { *x = (r / sx).round().clamp(-32767.0, 32767.0) as i16; }
}
/// Per image inside the front end: error, error of rounding the original alone, energy.
static STAGES: Mutex<[[f64; 3]; 4]> = Mutex::new([[0.0; 3]; 4]);
unsafe extern "C" fn front(stage: i32, y: *mut i8, lo: *mut i8, rows: i32, row: i32, s: *const f32, s1: f32) {
    let o = tinyasr::FRONT.lock().unwrap();
    let r = &o.as_ref().unwrap()[stage as usize];
    let (rows, row) = (rows as usize, row as usize);
    let y = unsafe { std::slice::from_raw_parts_mut(y, rows * row) };
    let mut e = [0f64; 3];
    for i in 0..rows {
        for j in 0..row {
            // the padded image has 3 more columns on each side
            let v = if stage == 2 { let (f, c) = (j / 128, j % 128); if !(3..22).contains(&f) { continue; } r[(i * 19 + f - 3) * 128 + c] } else { r[i * row + j] };
            let s = if s.is_null() { s1 } else { unsafe { *s.add(i) } };
            let low = (!lo.is_null()).then(|| unsafe { &mut *lo.add(i * row + j) });
            let steps = if low.is_some() { 128.0 } else { 1.0 };
            let q = (v / s * steps).round().clamp(-126.5 * steps, 126.5 * steps) / steps;
            e[0] += (v - (y[i * row + j] as f32 + low.as_ref().map_or(0.0, |l| **l as f32 / 128.0)) * s).powi(2) as f64;
            e[1] += (v - q * s).powi(2) as f64;
            e[2] += v.powi(2) as f64;
            let hi = (q + if low.is_some() { 0.5 } else { 0.0 }).floor();
            y[i * row + j] = hi as i8;
            if let Some(l) = low { *l = ((q - hi) * 128.0) as i8; }
        }
    }
    e.iter().zip(&mut STAGES.lock().unwrap()[stage as usize]).for_each(|(a, b)| *b += a);
}
fn hook_modules(feats: &[f32], t: usize, original: &dyn Fn() -> (Vec<f32>, usize)) -> (Vec<f32>, usize) {
    *tinyasr::TRACE.lock().unwrap() = Some(Vec::new());
    *tinyasr::FRONT.lock().unwrap() = Some(Vec::new());
    let r = original();
    *ORIGINAL.lock().unwrap() = (0, tinyasr::TRACE.lock().unwrap().take().unwrap());
    hook(feats, t, original);
    r
}

fn pcm(path: &str) -> Vec<f32> {
    std::fs::read(path).expect("pcm").chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect()
}

fn text(m: &tinyasr::Models, x: &[f32]) -> String {
    let mut f = tinyasr::Transcription::new(m, "pl", 1).unwrap();
    f.push(x);
    f.finish();
    let mut s = String::new();
    for w in f.by_ref().flatten() {
        if !w.join { s.push(' '); }
        s.push_str(&w.text);
    }
    s.trim().into()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    unsafe { k_wide = std::env::var_os("WIDE").is_some() as i32 };
    let models = concat!(env!("CARGO_MANIFEST_DIR"), "/../models");
    let model = || tinyasr::Models::load_file(format!("{models}/pl-cs-sk.tzf"), format!("{models}/silero_vad.onnx")).expect("model");
    match a.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["check", image] => {
            load(image);
            let want: std::collections::HashMap<u32, u32> = std::fs::read(format!("{image}.crc")).unwrap().chunks_exact(8)
                .map(|c| (u32::from_le_bytes(c[..4].try_into().unwrap()), u32::from_le_bytes(c[4..].try_into().unwrap()))).collect();
            let mut e = ENC.get().unwrap().lock().unwrap();
            let (mut h, mut c, mut i, mut ok) = (0, 0, 0, 0);
            while unsafe { encoder_crc(&mut **e, i, &mut h, &mut c) } != 0 {
                i += 1;
                if h != 0 { assert_eq!(want[&h], c, "matrix {}", i - 1); ok += 1; }
            }
            assert_eq!(ok, want.len());
            println!("{ok} matrices unpacked, all equal to the source");
        }
        ["calibrate", image, out, ref files @ ..] => {
            load(image);
            let m = model();
            { let mut e = ENC.get().unwrap().lock().unwrap(); e.calibrate = 1; e.calib = [0.0; CALIB]; }
            tinyasr::HOOK.set(hook).ok();
            for f in files { text(&m, &pcm(f)); }
            let e = ENC.get().unwrap().lock().unwrap();
            std::fs::write(out, e.calib.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
            println!("state {:.1}, front end {:.2?}\nlayers (ff1 ff2 ff3 nonlinear sa1 sa2 conv1 conv2):", e.calib[0], &e.calib[1..6]);
            e.calib[6..].chunks(8).for_each(|c| println!("{c:6.2?}"));
        }
        ["dump", image, file, out] => {
            load(image);
            tinyasr::LONGEST.store(10, Relaxed);
            *DUMP.lock().unwrap() = Some(out.into());
            tinyasr::HOOK.set(hook).ok();
            text(&model(), &pcm(file));
        }
        ["live", image, seconds, file] => {
            load(image);
            let x: Vec<i16> = std::fs::read(file).expect("pcm").chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
            let mut out = vec![0u8; 1 << 16];
            let n = unsafe { live_run(x.as_ptr(), x.len() as i32, (seconds.parse::<f32>().unwrap() * 31.25) as i32, out.as_mut_ptr(), out.len() as i32) };
            println!("{}", String::from_utf8_lossy(&out[..n as usize]).trim());
        }
        ["modules", image, file] => {
            load(image);
            ENC.get().unwrap().lock().unwrap().block = 1 << 20; // the hooks want whole images
            tinyasr::LONGEST.store(10, Relaxed);
            unsafe { encoder_trace = Some(trace); encoder_front = Some(front) };
            tinyasr::HOOK.set(hook_modules).ok();
            text(&model(), &pcm(file));
            let m = MODULES.lock().unwrap();
            let db = |a: f64, b: f64| 10.0 * (a / b).log10();
            for (n, s) in ["conv 0", "conv 1", "conv 2", "ConvNeXt"].iter().zip(&*STAGES.lock().unwrap()) { println!("{n}: {:.1} dB, rounding alone {:.1} dB", db(s[2], s[0]), db(s[2], s[1])); }
            println!("projection {:.1} dB\nerror below the module's own output (below the state), dB", db(m[0][2], m[0][1]));
            println!("layer {}", ["ff1", "nonlin", "sa1", "conv1", "ff2", "mid", "sa2", "conv2", "ff3", "norm"].map(|n| format!("{n:>12}")).concat());
            for (l, c) in m[1..].chunks(10).enumerate() {
                println!("{l:5} {}", c.iter().map(|v| format!("{:5.1} ({:4.1})", db(v[0], v[1]), db(v[2], v[1]))).collect::<Vec<_>>().join(""));
            }
        }
        [mode @ ("text" | "compare"), image, seconds, file] => {
            let m = model();
            let x = pcm(file);
            tinyasr::LONGEST.store(seconds.parse().unwrap(), Relaxed);
            if image != "original" { load(image); tinyasr::HOOK.set(hook).ok(); }
            let t = std::time::Instant::now();
            if mode == "compare" {
                COMPARE.store(2, Relaxed);
                println!("{}", text(&m, &x));
                COMPARE.store(0, Relaxed);
            }
            println!("{}", text(&m, &x));
            let s = SIGNAL.lock().unwrap();
            s.iter().for_each(|(s, d, t)| eprintln!("piece of {:5.2} s: signal to error {:.1} dB", *t as f64 / 100.0, 10.0 * (s / d).log10()));
            if image != "original" {
                let e = ENC.get().unwrap().lock().unwrap();
                eprintln!("{:.1} s; memory: internal {} of {} KB wanted, PSRAM {:.2} MB; {} of {} sums saturated", t.elapsed().as_secs_f64(), e.fast.peak >> 10, e.fast.size >> 10,
                    e.slow.peak as f64 / 1048576.0, unsafe { k_saturated }, unsafe { k_sums });
            }
        }
        _ => panic!("see the top of main.rs"),
    }
}
