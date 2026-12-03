"""Plano B quando a rede USB da Jetson cai: envia um arquivo pelo console serial (base64 em
pedaços confirmados um a um, md5 conferido no fim). Roda no Mac; é preciso estar logado no
console serial da Jetson (o prompt do shell, não a tela de login).

    python3 jetson/serial_upload.py /dev/cu.usbmodemXXXX model/eye_state.onnx /home/matt/helio-jetson/model/eye_state.onnx
"""
import base64
import hashlib
import os
import select
import sys
import termios
import time

port, local, remote = sys.argv[1:4]
fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
a = termios.tcgetattr(fd)
a[0] = 0; a[1] = 0; a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL; a[3] = 0
a[4] = a[5] = termios.B115200
a[6][termios.VMIN] = 0; a[6][termios.VTIME] = 0
termios.tcsetattr(fd, termios.TCSANOW, a)


def send(text):
    data = text.encode()
    while data:
        try:
            n = os.write(fd, data[:512])
            data = data[n:]
        except BlockingIOError:
            time.sleep(0.01)


def wait_for(marker, timeout=10.0):
    buf, end = b"", time.time() + timeout
    while time.time() < end:
        r, _, _ = select.select([fd], [], [], 0.1)
        if r:
            try:
                buf += os.read(fd, 65536)
            except BlockingIOError:
                pass
            if marker.encode() in buf:
                return buf.decode("utf-8", "replace")
    raise TimeoutError("sem resposta para %s: %r" % (marker, buf[-300:]))


raw = open(local, "rb").read()
md5 = hashlib.md5(raw).hexdigest()
send("stty -echo; : > %s.part; echo READY\r" % remote)
wait_for("READY")
CHUNK = 1500  # bytes -> 2000 chars base64 por linha (limite da linha do tty: 4095)
t0 = time.time()
for i in range(0, len(raw), CHUNK):
    b64 = base64.b64encode(raw[i:i + CHUNK]).decode()
    tag = "K%d" % i
    for attempt in range(3):
        try:
            send("echo %s | base64 -d >> %s.part && echo %s\r" % (b64, remote, tag))
            wait_for(tag)
            break
        except TimeoutError:
            if attempt == 2:
                raise
            # desfaz um pedaço possivelmente parcial: trunca no offset esperado
            send("\x03\rtruncate -s %d %s.part; echo T%d\r" % (i, remote, i))
            wait_for("T%d" % i)
    if (i // CHUNK) % 40 == 0:
        print("%d/%d bytes" % (i, len(raw)), flush=True)
send("md5sum %s.part | cut -c1-32 | sed 's/^/MD5=/'; stty echo\r" % remote)
out = wait_for("MD5=" + md5[:4], timeout=15)
send("mv %s.part %s; echo MOVED\r" % (remote, remote))
wait_for("MOVED")
print("ok %s %d bytes em %.1f s (md5 %s)" % (remote, len(raw), time.time() - t0, md5))
