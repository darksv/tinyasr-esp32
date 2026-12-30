//! The round 466 x 466 screen: a status line on top, the newest text below.
use crate::sys::Screen;
use crate::text::{Font, LARGE, SMALL, Text};

const SIZE: usize = 466;
const STRIP: usize = 16;
const TOP: i32 = 84;
const LINE: i32 = 38;
const LINES: usize = 9;
const STATUS_Y: usize = 34;
const STATUS_X: usize = 133;
const STATUS_W: usize = 200;
const STATUS_H: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum State { Listening, Speech, Transcribing, Error }

type Rgb = (u8, u8, u8);
const WHITE: Rgb = (255, 255, 255);

/// Pixels of a strip, sent row after row; the buffer belongs to whoever holds the screen.
struct Strip { px: [u16; SIZE * STRIP] }
static mut PIXELS: Strip = Strip { px: [0; SIZE * STRIP] };

/// RGB565 of a colour at a coverage of 0 to 15 over black, high byte first.
fn pixel((r, g, b): Rgb, a: u8) -> u16 {
    let k = |v: u8| v as u32 * a as u32 / 15;
    (((k(r) >> 3) << 11 | (k(g) >> 2) << 5 | k(b) >> 3) as u16).swap_bytes()
}

/// Draws `s` with its top left corner at (x, y) into the pixels of the rectangle (w wide) whose corner is (0, y0).
fn put(px: &mut [u16], w: usize, y0: i32, font: &Font, s: &str, mut x: i32, y: i32, colour: Rgb) {
    let h = (px.len() / w) as i32;
    for c in s.chars() {
        let g = font.glyph(c);
        for gy in 0..g.h {
            let py = y + g.top + gy as i32 - y0;
            if !(0..h).contains(&py) { continue }
            for gx in 0..g.w {
                let (a, q) = (g.at(gx, gy), x + g.left + gx as i32);
                if a > 0 && (0..w as i32).contains(&q) { px[py as usize * w + q as usize] = pixel(colour, a) }
            }
        }
        x += g.advance;
    }
}

/// Runs `f` with the screen and its buffer.
fn with_screen(f: impl FnOnce(&mut Screen, &mut [u16])) {
    let mut screen = Screen::take();
    // SAFETY: the buffer is only used here, by the task that holds the screen
    let px = unsafe { &mut *(&raw mut PIXELS.px) };
    f(&mut screen, px);
}

pub fn status(state: State) {
    let (s, colour): (&str, Rgb) = match state {
        State::Listening => ("Słucham", (150, 150, 160)),
        State::Speech => ("Mowa", (80, 230, 120)),
        State::Transcribing => ("Przepisuję", (255, 180, 60)),
        State::Error => ("Błąd", (255, 80, 80)),
    };
    with_screen(|screen, px| {
        let w = SMALL.width(s) + 20;
        let x = (STATUS_W as i32 - w) / 2;
        for y in (0..STATUS_H).step_by(STRIP) {
            let px = &mut px[..STATUS_W * STRIP];
            px.fill(0);
            // a dot before the word
            for r in 0..STRIP as i32 {
                for q in 0..12 {
                    let (dx, dy) = (2 * q - 11, 2 * (y as i32 + r) - 31);
                    if dx * dx + dy * dy <= 121 { px[(r * STATUS_W as i32 + x + q) as usize] = pixel(colour, 15) }
                }
            }
            put(px, STATUS_W, y as i32, &SMALL, s, x + 20, (STATUS_H as i32 - SMALL.height()) / 2, colour);
            screen.draw(STATUS_X, STATUS_Y + y, STATUS_W, STRIP, px);
        }
    });
}

/// Width of the circle over the whole height of line `i`, less a margin.
fn line_width(i: usize) -> i32 {
    let y = TOP + i as i32 * LINE;
    let d = (y - 233).abs().max((y + LINE - 233).abs());
    2 * (233 * 233 - d * d).max(0).isqrt() - 28
}

pub struct Ui { pub text: Text }
impl Ui {
    pub fn new() -> Ui { Ui { text: Text::new() } }

    /// Lines of `s` as (start, end); the number of lines, or None if it does not fit.
    fn wrap(s: &str, lines: &mut [(usize, usize); LINES]) -> Option<usize> {
        let space = LARGE.glyph(' ').advance;
        let (mut n, mut used) = (0, 0);
        let mut at = 0;
        for word in s.split(' ') {
            let (from, w) = (at, LARGE.width(word));
            at += word.len() + 1;
            if n > 0 && used + space + w <= line_width(n - 1) {
                used += space + w;
                lines[n - 1].1 = from + word.len();
                continue;
            }
            // a word wider than the line is cut by the edge of the screen
            while n < LINES && w > line_width(n) && line_width(n) < line_width(LINES / 2) && n < LINES / 2 {
                lines[n] = (from, from);
                n += 1;
            }
            if n == LINES { return None }
            lines[n] = (from, from + word.len());
            n += 1;
            used = w;
        }
        Some(n)
    }

    /// The whole screen: as many of the last words as fit.
    pub fn draw(&self, state: State) {
        let mut s = self.text.as_str();
        let mut lines = [(0, 0); LINES];
        let n = loop {
            if s.is_empty() { break 0 }
            if let Some(n) = Self::wrap(s, &mut lines) { break n }
            s = s.split_once(' ').map_or("", |(_, rest)| rest);
        };
        with_screen(|screen, px| {
            for y in (TOP as usize..SIZE).step_by(STRIP) {
                let h = STRIP.min(SIZE - y);
                let px = &mut px[..SIZE * h];
                px.fill(0);
                for (i, &(a, b)) in lines[..n].iter().enumerate() {
                    let ly = TOP + i as i32 * LINE;
                    if ly + LINE <= y as i32 || ly >= (y + h) as i32 { continue }
                    let line = &s[a..b];
                    put(px, SIZE, y as i32, &LARGE, line, (SIZE as i32 - LARGE.width(line)) / 2, ly, WHITE);
                }
                screen.draw(0, y, SIZE, h, px);
            }
        });
        status(state);
    }
}
