"""Plays a WAV (or none) and saves what the board, built with RECORD, heard: record.py PORT WAV OUT.pcm"""
import re, serial, struct, sys, time, winsound
sys.stdout.reconfigure(encoding='utf8')
p = serial.Serial(); p.port, p.baudrate, p.timeout, p.dtr, p.rts = sys.argv[1], 115200, .05, False, False; p.open(); p.set_buffer_size(1 << 20)
end, b, playing = time.time() + 90, bytearray(), False
while time.time() < end and b'end of recording' not in b:
    b += p.read(65536)
    if not playing and b'recognizer: ' in b:
        playing = True
        if sys.argv[2] != 'none': winsound.PlaySound(sys.argv[2], winsound.SND_FILENAME | winsound.SND_ASYNC)
rows = {int(i, 16): r for i, r in re.findall(rb'\n#([0-9a-f]{4})([0-9a-f]{2048})(?=\r?\n)', b)}
print(len(rows), 'chunks of 1096')
with open(sys.argv[3], 'wb') as f:
    for i in range(1096): f.write(struct.pack('<512h', *struct.unpack('>512h', bytes.fromhex(rows.get(i, b'0' * 2048).decode()))))
t = re.sub(rb'\n#[0-9a-f]*', b'', bytes(b)).decode('utf8', 'replace'); i = t.find('board: ')
print('\n'.join(l for l in t[max(i, 0):].splitlines() if l.strip()))
