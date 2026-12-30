//! The application: the microphone's task, and the transcription shown on the round screen.
#![no_std]

mod sys;
mod text;
mod ui;

use core::sync::atomic::{AtomicBool, Ordering::Relaxed};

const CHUNK: usize = 512;
static READY: AtomicBool = AtomicBool::new(false);

/// Feeds the recognizer with the microphone's audio, 32 ms at a time.
#[unsafe(no_mangle)]
extern "C" fn mic_task(_: *mut core::ffi::c_void) {
    let mut x = [0i16; CHUNK];
    loop {
        if sys::microphone(&mut x) { sys::push(&x) } else { sys::sleep(10) }
    }
}

/// Transcribes for ever. `error`: what went wrong at the start.
#[unsafe(no_mangle)]
extern "C" fn app_run(error: *const core::ffi::c_char) {
    let mut ui = ui::Ui::new();
    if !error.is_null() {
        // SAFETY: a string literal of the C code
        ui.text.push(unsafe { core::ffi::CStr::from_ptr(error) }.to_str().unwrap_or("?"));
        ui.draw(ui::State::Error);
        loop { sys::sleep(1000) }
    }
    ui.draw(ui::State::Listening);
    READY.store(true, Relaxed);
    let mut piece = [0u8; 1024];
    loop {
        // the screen says "transcribing" from the task of the status while this one computes
        match sys::next(&mut piece) {
            Some("") => ui.draw(ui::State::Listening),
            Some(s) => {
                ui.text.push(s);
                ui.draw(ui::State::Listening);
            }
            None => sys::sleep(30),
        }
    }
}

/// Keeps the status line current: it runs beside the transcription, which takes seconds.
#[unsafe(no_mangle)]
extern "C" fn status_task(_: *mut core::ffi::c_void) {
    let mut last = None;
    loop {
        sys::sleep(100);
        if !READY.load(Relaxed) { continue }
        let state = match (sys::speaking(), sys::busy()) {
            (true, _) => ui::State::Speech,
            (_, true) => ui::State::Transcribing,
            _ => ui::State::Listening,
        };
        if last != Some(state) {
            ui::status(state);
            last = Some(state);
        }
    }
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    sys::abort()
}
