"""Glyphs of DejaVu Sans for firmware/app: font.py OUT SIZE...
Per size a file OUT SIZE.bin: u16 count, u8 line height, u8 ascent, then 12 bytes a glyph (u16 code, u8 width, u8 height,
i8 left, i8 top, u8 advance, u8 0, u32 offset of its 4-bit rows, each row in whole bytes), sorted by code."""
import os, struct, sys
from PIL import Image, ImageDraw, ImageFont
CHARS = [chr(c) for c in range(32, 127)]+list('ąćęłńóśźżĄĆĘŁŃÓŚŹŻáéíýčďěňřšťůžäôľĺŕöüßÁÉÍČŠŽÄÖÜ„”“’«»–—…°€§·')
for size in map(int, sys.argv[2:]):
    f = ImageFont.truetype(os.path.join(os.path.dirname(__file__), 'DejaVuSans.ttf'), size); asc, desc = f.getmetrics(); rows, data = [], b''
    for c in sorted(set(CHARS)):
        x0, y0, x1, y1 = f.getbbox(c); w, h = x1-x0, y1-y0
        im = Image.new('L', (max(w, 1), max(h, 1))); ImageDraw.Draw(im).text((-x0, -y0), c, 255, font=f); at = len(data)
        for y in range(h):
            r = [im.getpixel((x, y))*15//255 for x in range(w)]+[0]*(w & 1)
            data += bytes(r[i] << 4 | r[i+1] for i in range(0, len(r), 2))
        rows.append(struct.pack('<HBBbbBBI', ord(c), w, h, x0, y0, round(f.getlength(c)), 0, at))
    open(f'{sys.argv[1]}{size}.bin', 'wb').write(struct.pack('<HBB', len(rows), asc+desc, asc)+b''.join(rows)+data)
