//! Glyphs, and the words that are still on the screen.

/// A font of tools/font.py.
pub struct Font(&'static [u8]);
pub struct Glyph { pub w: usize, pub h: usize, pub left: i32, pub top: i32, pub advance: i32, rows: &'static [u8] }

pub static LARGE: Font = Font(include_bytes!("font28.bin"));
pub static SMALL: Font = Font(include_bytes!("font18.bin"));

impl Font {
    fn count(&self) -> usize { u16::from_le_bytes([self.0[0], self.0[1]]) as usize }
    pub fn height(&self) -> i32 { self.0[2] as i32 }
    /// The glyph of `c`, or of '?'.
    pub fn glyph(&self, c: char) -> Glyph {
        let n = self.count();
        let row = |i: usize| &self.0[4 + i * 12..16 + i * 12];
        let code = |i: usize| u16::from_le_bytes([row(i)[0], row(i)[1]]) as u32;
        let find = |c: char| {
            let (mut a, mut b) = (0, n);
            while a < b {
                let m = (a + b) / 2;
                if code(m) < c as u32 { a = m + 1 } else { b = m }
            }
            (a < n && code(a) == c as u32).then_some(a)
        };
        let r = row(find(c).or_else(|| find('?')).unwrap_or(0));
        let at = 4 + n * 12 + u32::from_le_bytes([r[8], r[9], r[10], r[11]]) as usize;
        let (w, h) = (r[2] as usize, r[3] as usize);
        Glyph { w, h, left: r[4] as i8 as i32, top: r[5] as i8 as i32, advance: r[6] as i32, rows: &self.0[at..at + w.div_ceil(2) * h] }
    }
    pub fn width(&self, s: &str) -> i32 { s.chars().map(|c| self.glyph(c).advance).sum() }
}
impl Glyph {
    /// Coverage 0 to 15.
    pub fn at(&self, x: usize, y: usize) -> u8 {
        let b = self.rows[y * self.w.div_ceil(2) + x / 2];
        if x % 2 == 0 { b >> 4 } else { b & 15 }
    }
}

/// The end of the transcription.
pub struct Text { buf: [u8; 1024], len: usize }
impl Text {
    pub const fn new() -> Text { Text { buf: [0; 1024], len: 0 } }
    pub fn as_str(&self) -> &str { core::str::from_utf8(&self.buf[..self.len]).unwrap_or("") }
    /// Adds a piece; the oldest words go when there is no more room.
    pub fn push(&mut self, s: &str) {
        let s = s.trim();
        let tail = s.len().saturating_sub(self.buf.len() / 2);
        let s = &s[(tail..=s.len()).find(|&i| s.is_char_boundary(i)).unwrap_or(s.len())..];
        let need = s.len() + 1;
        if self.len + need > self.buf.len() {
            let from = self.len + need - self.buf.len();
            let from = self.buf[from..self.len].iter().position(|&b| b == b' ').map_or(self.len, |i| from + i + 1);
            self.buf.copy_within(from..self.len, 0);
            self.len -= from;
        }
        if self.len > 0 {
            self.buf[self.len] = b' ';
            self.len += 1;
        }
        self.buf[self.len..self.len + s.len()].copy_from_slice(s.as_bytes());
        self.len += s.len();
    }
}
