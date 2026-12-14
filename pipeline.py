"""Run a fresh training if needed, then evaluate the final checkpoint in the native simulator."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from protocol import ROOT,ARMS,BANKS,make_spec,HAND2_SHA,manifest,TASKS,SEEDS

def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n");tmp.replace(path)
_lease_fd=None
def invoke(cmd,log):
    with log.open("ab",buffering=0) as f:
        f.write(f"\n--- {time.ctime()} ---\n".encode())
        subprocess.run([sys.executable,"-u",*map(str,cmd)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True,pass_fds=(() if _lease_fd is None else (_lease_fd,)))
def train_and_score(task,arm,seed):
    row=make_spec(task,arm,seed); base=ROOT/"runs"/row["id"]; base.mkdir(parents=True,exist_ok=True)
    state=lambda phase,**kw: atomic(base/"stage.json", dict(phase=phase,at=time.time(),**kw))
    # A retry reuses verified training and evaluation files. Never initialize from
    # a partial checkpoint with a rebuilt replay. Incomplete attempts stay visible.
    verified=sorted(base.glob("train-*/verified.json"))
    assert len(verified)<=1,base
    if not verified:
        attempt=len(list(base.glob("train-*")))+1
        folder=base/f"train-{attempt}"
        state("training",folder=str(folder))
        invoke([ROOT/"one_train.py",task,arm,seed,folder],base/f"training{attempt}.log")
    else: folder=verified[0].parent
    check=json.loads((folder/"verified.json").read_text())
    assert all(check[k]==row[k] for k in ("task","arm","seed"))
    if task=="hand2-reorient":
        assert check["input_dim"]==193 and check["layout_reference_sha256"]==HAND2_SHA
    ck=folder/"model_final.pt"
    for s in BANKS:
        out=base/f"eval_{s}.json"
        if out.exists(): continue
        state("evaluation",bank=s)
        invoke([ROOT/"evaluate.py",task,s,out,f"{arm}={ck}"],base/f"evaluation_{s}.log")
    state("complete",checkpoint=str(ck));atomic(base/"complete.json",dict(checkpoint=str(ck),**check))
def pair(task,seed):
    folder=ROOT/"eval"/f"{task}_s{seed}"; folder.mkdir(parents=True,exist_ok=True)
    for bank in BANKS:
        out=folder/f"paired_{bank}.json"
        if out.exists(): continue
        series={}
        for arm in ARMS:
            rd=ROOT/"runs"/make_spec(task,arm,seed)["id"]
            if task=="hand2-reorient":
                check=json.loads((rd/"complete.json").read_text())
                assert check["input_dim"]==193 and check["layout_reference_sha256"]==HAND2_SHA
            series[arm]=json.loads((rd/f"eval_{bank}.json").read_text())
        hashes={r["initial_cases_sha256"] for r in series.values()}
        if len(hashes)==1:
            common=dict(series[ARMS[0]])
            common.update(policies={arm:r["policies"][arm] for arm,r in series.items()},pairing="same verified starting bank and goal tape / pen references")
            atomic(out,common)
        else:
            # Warp may differ slightly across independent GPU starts. Score all seven
            # from one restorable simulator snapshot in that case.
            entries=[f"{arm}={r['policies'][arm]['checkpoint']}" for arm,r in series.items()]
            invoke([ROOT/"evaluate.py",task,bank,out,*entries],folder/f"replay_{bank}.log")
            r=json.loads(out.read_text()); r["pairing"]="shared in-process simulator snapshot";atomic(out,r)
    atomic(folder/"complete.json",dict(task=task,seed=seed,banks=list(BANKS)))
    # These files have a single writer even if two groups finish together.
    import fcntl
    from report import summarize
    with (ROOT/"eval"/"comparison_reports.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        summarize(split_only=True)
def run_row(row, *, blocking=False, alternate_for=None, primary=False):
    """Return False only if another process owns this manifest row."""
    global _lease_fd
    job = row["id"]
    state = ROOT / "state"
    locks = state / "job_locks"
    locks.mkdir(parents=True,exist_ok=True)
    complete = ROOT / "runs" / job / "complete.json"
    if complete.is_file():
        return True
    with (locks / (job + ".lock")).open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            return False
        if complete.is_file():
            return True
        # Charge any failed backfill to its own queue row on the next regular dispatch.
        failure = state / ("backfill_failure_" + job + ".json")
        if primary and failure.is_file():
            if alternate_for:
                return False
            failure.replace(failure.with_suffix(".reported"))
            raise RuntimeError("Previous backfill failed for " + job + "; see its training/evaluation log")
        note = state / ("dispatch_" + str(os.getpid()) + ".json")
        if alternate_for:
            atomic(note, dict(requested=alternate_for, actual=job, started=time.time(),
                              gpu=os.environ.get("CUDA_VISIBLE_DEVICES")))
            print(f"Claimed {job} while {alternate_for} is busy", flush=True)
        _lease_fd = lease.fileno()
        try:
            args = row["task"], row["arm"], row["seed"]
            try:
                train_and_score(*args)
            except subprocess.CalledProcessError:
                refund = state / ("replacement_retry_" + job + ".json")
                if not refund.is_file():
                    raise
                refund.rename(refund.with_suffix(".used"))
                train_and_score(*args)
        except Exception as exc:
            if not alternate_for:
                raise
            atomic(failure, dict(job=job, requested=alternate_for, time=time.time(), error=repr(exc)))
            print(f"Backfill {job} failed: {exc!r}", flush=True)
        finally:
            _lease_fd = None
            if alternate_for:
                note.unlink(missing_ok=True)
        return True

def run_primary(requested):
    # The live queue expects this particular row's completion marker at exit.
    # Keep its lane busy with other manifest rows while another machine owns it.
    rows = [r for r in manifest() if r["id"] != requested["id"]]
    assigned = ROOT / "state/two5090/assigned.json"
    if assigned.exists():
        secondary = {r["id"] for r in json.loads(assigned.read_text())}
        rows.sort(key=lambda r: r["id"] in secondary)
    while not run_row(requested, primary=True):
        for row in rows:
            if (ROOT / "runs" / row["id"] / "complete.json").is_file():
                continue
            if run_row(row, alternate_for=requested["id"], primary=True):
                break
        else:
            time.sleep(8)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task", choices=TASKS);p.add_argument("arm", choices=(*ARMS, "pair"));p.add_argument("seed",type=int,choices=SEEDS);a=p.parse_args()
    if a.arm=="pair":pair(a.task,a.seed)
    else:
        row = make_spec(a.task, a.arm, a.seed)
        if os.environ.get("DEX_TRY_LOCK") == "1":
            sys.exit(0 if run_row(row) else 75)
        if os.environ.get("DEX_PRIMARY_QUEUE") == "1":
            run_primary(row)
        else:
            run_row(row, blocking=True)
