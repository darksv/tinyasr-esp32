"""Prints what the board says until SECONDS pass or TEXT comes: listen.py PORT SECONDS TEXT"""
import serial, sys, time
p = serial.Serial(); p.port, p.baudrate, p.timeout, p.dtr, p.rts = sys.argv[1], 115200, .2, False, False; p.open()
end, b = time.time()+float(sys.argv[2]), b''
while time.time() < end and sys.argv[3].encode() not in b: b += p.read(4096)
time.sleep(.3); b += p.read(p.in_waiting); t = b.decode('utf8', 'replace'); i = t.find('Calling app_main'); sys.stdout.reconfigure(encoding='utf8'); print(t[i+20 if i >= 0 else 0:])
