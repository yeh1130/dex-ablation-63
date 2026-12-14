"""Distribute a subset of the existing manifest to two GPUs on a secondary host."""
import fcntl
import json
import os
import socket
import subprocess
import sys
import time
from prepare import check_inputs, selected_gpus
from protocol import ROOT, manifest
from pipeline import atomic

STATE = ROOT / "state/two5090"

def plan():
    rows = manifest()
    ids = [19,20] + [seed_block*21 + 3*i + (i+seed_block)%3 for seed_block in (1,2) for i in range(7)]
    return [rows[i] for i in ids]

def state(gpu, **fields):
    atomic(STATE/f"lane{gpu}.json", dict(host=socket.gethostname(),gpu=gpu,time=time.time(),**fields))

def event(gpu, **fields):
    with (STATE/f"events{gpu}.jsonl").open("a") as f:
        print(json.dumps(dict(time=time.time(), **fields)), file=f)

def lane(gpu, device):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=device, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", DEX_TRY_LOCK="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               TORCHINDUCTOR_COMPILE_THREADS="4")
    for row in plan()[gpu::2]:
        job=row["id"]
        if (ROOT/"runs"/job/"complete.json").exists():
            event(gpu,job=job,result="already complete")
            continue
        state(gpu,phase="pipeline",job=job,pid=os.getpid())
        with (STATE/f"{job}.log").open("ab") as f:
            rc=subprocess.call([sys.executable,"-u",ROOT/"pipeline.py",row["task"],row["arm"],str(row["seed"])],
                               env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        event(gpu,job=job,returncode=rc)
        if rc==75:continue # Owned by the four-GPU queue. It remains responsible for this job.
        if rc or not (ROOT/"runs"/job/"complete.json").exists():
            state(gpu,phase="error",job=job,returncode=rc)
            return rc or 1 # Primary queue will pick up any incomplete runs.
    return 0

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "lane"))
    parser.add_argument("index", type=int, nargs="?", choices=(0, 1))
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(), indent=2))
        return 0
    if args.index is None:
        parser.error("lane requires index 0 or 1")
    check_inputs()
    devices = selected_gpus()
    if len(devices) != 2:
        parser.error("Select two GPUs with CUDA_VISIBLE_DEVICES")
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "assignment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        atomic(STATE / "assigned.json", plan())
    with (STATE / f"supervise{args.index}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rc = lane(args.index, devices[args.index])
        if rc == 0:
            state(args.index, phase="complete", returncode=0)
        return rc


if __name__ == "__main__":
    sys.exit(main())
