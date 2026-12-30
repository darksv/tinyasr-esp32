"""Makes third_party/tinyasr from third_party/original (commit c2e03f26442ab2e4b9e14c3919a85eede2f86d84 of
https://github.com/dkaraush/tinyasr) with hooks for host/: the encoder, the longest piece, the states on the way."""
import pathlib, shutil
root = pathlib.Path(__file__).parent.parent/'third_party'; shutil.copytree(root/'original', root/'tinyasr', dirs_exist_ok=True)
d = root/'tinyasr/src'
def sub(f, a, b):
    s = (d/f).read_text(encoding='utf8')
    assert s.count(a) == 1, (f, a, s.count(a)); (d/f).write_text(s.replace(a, b), encoding='utf8', newline='\n')
sub('lib.rs', 'mod compat;\n', '''/// tinyasr-esp32: replaces `encode_full` (features t x 80, t, the original) -> frames x 512, frames.
pub type Hook = fn(&[f32], usize, &dyn Fn() -> (alloc::vec::Vec<f32>, usize)) -> (alloc::vec::Vec<f32>, usize);
pub static HOOK: std::sync::OnceLock<Hook> = std::sync::OnceLock::new();
/// tinyasr-esp32: the longest piece in seconds.
pub static LONGEST: core::sync::atomic::AtomicI64 = core::sync::atomic::AtomicI64::new(20);
mod compat;
''')
sub('model.rs', '    pub fn encode_full(&self, feats: &[f32], t: usize, lang: usize) -> (Vec<f32>, usize) {\n', '''    pub fn encode_full(&self, feats: &[f32], t: usize, lang: usize) -> (Vec<f32>, usize) {
        match crate::HOOK.get() {
            Some(h) => h(feats, t, &|| self.encode_original(feats, t, lang)),
            None => self.encode_original(feats, t, lang),
        }
    }

    fn encode_original(&self, feats: &[f32], t: usize, lang: usize) -> (Vec<f32>, usize) {
''')
s = (d/'file.rs').read_text(encoding='utf8')
if 'LONGEST' not in s:
    s = s.replace('use crate::session::{CAP, FR', 'use crate::session::{FR')
    import re
    n = len(re.findall(r'\bCAP\b', s)); s = re.sub(r'\bCAP\b', '(crate::LONGEST.load(core::sync::atomic::Ordering::Relaxed) * SR)', s); print('CAP uses replaced:', n)
    (d/'file.rs').write_text(s, encoding='utf8', newline='\n')
# the state after each module, for `host modules`
sub('lib.rs', 'mod compat;\n', '''/// tinyasr-esp32: the encoder state after the front end and after every module, when recording.
pub static TRACE: std::sync::Mutex<Option<alloc::vec::Vec<alloc::vec::Vec<f32>>>> = std::sync::Mutex::new(None);
pub(crate) fn trace(x: &[f32]) { if let Some(t) = &mut *TRACE.lock().unwrap() { t.push(x.to_vec()); } }
mod compat;
''')
s = (d/'model.rs').read_text(encoding='utf8')
if 'crate::trace' not in s:
    a, b = s.index('        let w = self.attn.apply(x, t, key'), s.index('        give(orig);\n        give(w);'); body = s[a:b]
    import re
    body = re.sub(r'(        self\.\w+\.add_to\(x, t.*?\);\n)', r'\1        crate::trace(x);\n', body)
    body = body.replace('&self.bypass_mid));\n', '&self.bypass_mid));\n        crate::trace(x);\n')+'        crate::trace(x);\n'
    s = s[:a]+body+s[b:]
    c = '        self.encode(e, tc, None, &[])\n'; assert s.count(c) == 1; s = s.replace(c, '        crate::trace(&e);\n'+c)
    (d/'model.rs').write_text(s, encoding='utf8', newline='\n')
sub('lib.rs', 'pub(crate) fn trace(', '''/// The same for the images inside the front end: after each convolution and after the ConvNeXt.
pub static FRONT: std::sync::Mutex<Option<alloc::vec::Vec<alloc::vec::Vec<f32>>>> = std::sync::Mutex::new(None);
pub(crate) fn front(x: &[f32]) { if let Some(t) = &mut *FRONT.lock().unwrap() { t.push(x.to_vec()); } }
pub(crate) fn trace(''')
sub('model.rs', '        give(x0);\n', '        crate::front(&x0);\n        crate::front(&x1);\n        give(x0);\n')
sub('model.rs', '        give(x1);\n        (x, t)', '        give(x1);\n        crate::front(&x);\n        (x, t)')
sub('model.rs', '            drop(rows);\n', '            drop(rows);\n            crate::front(&x);\n')
