"""Sinais vitais da Jetson a partir do tegrastats (uma linha por intervalo)."""
import re
import subprocess
import threading

_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
_CPU = re.compile(r"CPU \[([^\]]*)\]")
_GPU = re.compile(r"GR3D_FREQ (\d+)%")
_TEMP = re.compile(r"(\w+)@(-?[\d.]+)C")
_POWER = re.compile(r"POM_5V_IN (\d+)/")
_IGNORED_TEMPS = ("PMIC", "thermal")


def parse_tegrastats(line):
    """Uma linha do tegrastats -> dict (ram_used_mb, ram_total_mb, cpu_pct, gpu_pct, temp_c, power_mw),
    ou None se a linha não for do tegrastats."""
    ram = _RAM.search(line)
    if not ram:
        return None
    cpu = _CPU.search(line)
    loads = []
    if cpu:
        for core in cpu.group(1).split(","):
            m = re.match(r"\s*(\d+)%", core)
            if m:
                loads.append(int(m.group(1)))
    gpu = _GPU.search(line)
    temps = [float(v) for name, v in _TEMP.findall(line) if name not in _IGNORED_TEMPS]
    power = _POWER.search(line)
    return {
        "ram_used_mb": int(ram.group(1)),
        "ram_total_mb": int(ram.group(2)),
        "cpu_pct": sum(loads) / float(len(loads)) if loads else None,
        "gpu_pct": int(gpu.group(1)) if gpu else None,
        "temp_c": max(temps) if temps else None,
        "power_mw": int(power.group(1)) if power else None,
    }


class VitalsThread(threading.Thread):
    """Roda `tegrastats --interval N` e chama callback(dict) a cada linha. Sem tegrastats (Mac), não faz nada."""

    def __init__(self, callback, interval_ms=1000, log=None):
        threading.Thread.__init__(self)
        self.daemon = True
        self.callback = callback
        self.interval_ms = interval_ms
        self.log = log or (lambda text: None)

    def run(self):
        try:
            proc = subprocess.Popen(["tegrastats", "--interval", str(self.interval_ms)],
                                    stdout=subprocess.PIPE, universal_newlines=True)
        except OSError:
            self.log("tegrastats indisponivel: sem sinais vitais")
            return
        for line in proc.stdout:
            vitals = parse_tegrastats(line)
            if vitals is not None:
                self.callback(vitals)


def power_mode():
    """Modo do nvpmodel (ex.: MAXN) ou None."""
    try:
        out = subprocess.check_output(["nvpmodel", "-q"], stderr=subprocess.STDOUT, universal_newlines=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    m = re.search(r"NV Power Mode:\s*(\S+)", out)
    return m.group(1) if m else None
