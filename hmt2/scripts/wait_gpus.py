"""Pre-flight for training jobs: refuse to start on GPUs whose memory is held elsewhere.

Some MI210s on this cluster keep VRAM after a GPU process is killed (scancel / torchrun teardown after an OOM): c00 and c01
show 13-35 GiB used with no process attached. A training job that starts on such a GPU OOMs (and, when killed, leaks more).
Default: wait (up to `timeout` s) until every visible GPU is >=95% free. With MIN_FREE_GIB set, require that much free
memory on every visible GPU instead. Exits 3 (job script aborts) if the condition is not met."""
import os, sys, time
import torch

timeout = float(sys.argv[1]) if len(sys.argv) > 1 else 900
need = float(os.environ.get("MIN_FREE_GIB", 0))
t0 = time.time()
while True:
    free = [torch.cuda.mem_get_info(i) for i in range(torch.cuda.device_count())]
    ok = all((f / 2**30 >= need) if need else (f / t > 0.95) for f, t in free)
    msg = " ".join(f"gpu{i}:{f / 2**30:.1f}/{t / 2**30:.1f}GiB" for i, (f, t) in enumerate(free))
    if ok or time.time() - t0 > timeout:
        print(f"[wait_gpus] {'ok' if ok else 'TIMEOUT'} (need {'%.0f GiB' % need if need else '95%% free'}) "
              f"after {time.time() - t0:.0f}s: {msg}", flush=True)
        sys.exit(0 if ok else 3)
    print(f"[wait_gpus] waiting: {msg}", flush=True)
    time.sleep(20)
