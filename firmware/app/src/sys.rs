//! What the C side offers (main/main.c, main/board.c).
use core::ffi::{c_char, c_int};

mod c {
    use super::*;
    unsafe extern "C" {
        pub fn abort() -> !;
        pub fn board_microphone(x: *mut i16, n: c_int) -> c_int;
        pub fn board_draw(x0: c_int, y0: c_int, x1: c_int, y1: c_int, pixels: *const u16);
        pub fn board_screen(take: c_int);
        pub fn asr_push(x: *const i16);
        pub fn asr_next(text: *mut c_char, size: c_int) -> c_int;
        pub fn asr_speaking() -> c_int;
        pub fn asr_busy() -> c_int;
        pub fn sleep_ms(ms: c_int);
    }
}

pub fn abort() -> ! {
    // SAFETY: no preconditions
    unsafe { c::abort() }
}
/// Fills `x` with the next samples (16 kHz); waits for them.
pub fn microphone(x: &mut [i16]) -> bool {
    // SAFETY: writes at most x.len() samples
    unsafe { c::board_microphone(x.as_mut_ptr(), x.len() as c_int) != 0 }
}
pub fn push(x: &[i16; crate::CHUNK]) {
    // SAFETY: reads CHUNK samples; only the microphone's task calls it
    unsafe { c::asr_push(x.as_ptr()) }
}
/// Transcribes the next piece if there is one.
pub fn next(buf: &mut [u8]) -> Option<&str> {
    // SAFETY: writes at most buf.len() bytes; only the main task calls it
    let n = unsafe { c::asr_next(buf.as_mut_ptr().cast(), buf.len() as c_int) };
    let s = buf.get(..usize::try_from(n).ok()?)?;
    // the piece may have been cut inside a letter
    Some(match core::str::from_utf8(s) {
        Ok(s) => s,
        Err(e) => core::str::from_utf8(&s[..e.valid_up_to()]).unwrap_or(""),
    })
}
pub fn speaking() -> bool {
    // SAFETY: reads a flag
    unsafe { c::asr_speaking() != 0 }
}
pub fn busy() -> bool {
    // SAFETY: reads a flag
    unsafe { c::asr_busy() != 0 }
}
pub fn sleep(ms: u32) {
    // SAFETY: called from a task
    unsafe { c::sleep_ms(ms as c_int) }
}
/// The screen for one task at a time.
pub struct Screen(());
impl Screen {
    pub fn take() -> Screen {
        // SAFETY: a mutex, given back when the value is dropped
        unsafe { c::board_screen(1) };
        Screen(())
    }
    /// Copies pixels (RGB565, high byte first) to the rectangle; returns when they are sent.
    pub fn draw(&mut self, x: usize, y: usize, w: usize, h: usize, pixels: &[u16]) {
        assert!(pixels.len() >= w * h);
        // SAFETY: the length was checked and the call waits for the transfer
        unsafe { c::board_draw(x as c_int, y as c_int, (x + w) as c_int, (y + h) as c_int, pixels.as_ptr()) }
    }
}
impl Drop for Screen {
    fn drop(&mut self) {
        // SAFETY: taken in `take`
        unsafe { c::board_screen(0) }
    }
}
