def _noos_probe():
    import json, os, re, subprocess, time
    linux = os.path.exists("/proc/stat")
    if not linux:
        import psutil  # Comes with ipykernel.

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None  # nvidia-smi prints [N/A] for unsupported fields

    def run(*args):
        try:
            return subprocess.run(args, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None

    def cpu():
        if not linux:
            t = psutil.cpu_times()
            return t.user + t.system + t.idle, t.idle  # On Windows "system" includes interrupts.
        v = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
        return sum(v), v[3] + v[4]

    def net():
        if not linux:
            n = psutil.net_io_counters()
            return n.bytes_recv, n.bytes_sent
        rx = tx = 0
        for line in open("/proc/net/dev").readlines()[2:]:
            name, data = line.split(":", 1)
            if name.strip() != "lo":
                f = data.split()
                rx += int(f[0])
                tx += int(f[8])
        return rx, tx

    c0, n0, t0 = cpu(), net(), time.monotonic()
    time.sleep(0.25)
    c1, n1, dt = cpu(), net(), time.monotonic() - t0
    total = c1[0] - c0[0]
    if linux:
        mem = {k: int(v.split()[0]) / 1024 for k, v in (l.split(":", 1) for l in open("/proc/meminfo"))}
    else:
        m = psutil.virtual_memory()
        mem = {"MemTotal": m.total / 2**20, "MemAvailable": m.available / 2**20}

    fields = ["index", "uuid", "name", "memory.total", "memory.free", "memory.used", "utilization.gpu",
              "utilization.memory", "temperature.gpu", "power.draw", "power.limit", "compute_cap", "driver_version"]
    gpus, driver, cuda = [], None, None
    r = run("nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits")
    if r and r.returncode == 0:
        for line in r.stdout.strip().splitlines():
            v = [x.strip() for x in line.split(",")]
            driver = v[12]
            gpus.append(dict(
                index=int(v[0]), uuid=v[1], name=v[2], memory_total_mib=num(v[3]), memory_free_mib=num(v[4]),
                memory_used_mib=num(v[5]), utilization_pct=num(v[6]), memory_utilization_pct=num(v[7]),
                temperature_c=num(v[8]), power_w=num(v[9]), power_limit_w=num(v[10]),
                compute_capability=v[11] if num(v[11]) is not None else None))
        head = run("nvidia-smi")
        m = re.search(r"CUDA[^:|]*Version:\s*([\d.]+)", head.stdout) if head else None
        cuda = m.group(1) if m else None
    uptime = float(open("/proc/uptime").read().split()[0]) if linux else time.time() - psutil.boot_time()
    try:
        # Process 1 starts with the container. The text after ")" begins with field 3.
        started = int(open("/proc/1/stat").read().rpartition(")")[2].split()[19]) / os.sysconf("SC_CLK_TCK")
        session = max(0.0, uptime - started)
    except (OSError, ValueError, IndexError):
        session = None if linux else uptime
    print("NOOS_PROBE " + json.dumps(dict(
        gpus=gpus, cuda_version=cuda, driver_version=driver, cpu_cores=os.cpu_count(),
        cpu_pct=100 * (1 - (c1[1] - c0[1]) / total) if total else None,
        ram_total_mib=mem.get("MemTotal"), ram_available_mib=mem.get("MemAvailable"),
        net_rx_bytes_per_s=(n1[0] - n0[0]) / dt, net_tx_bytes_per_s=(n1[1] - n0[1]) / dt,
        uptime_s=uptime, session_s=session)))


_noos_probe()
