"""Primary GPU queue. Persist phase transitions and score paired banks."""
import fcntl, json, os, signal, subprocess, sys, time
from prepare import check_inputs, selected_gpus
from protocol import ROOT,TASKS,ARMS,SEEDS,BANKS,manifest,make_spec
from pipeline import atomic
from report import summarize

def main():
    state=ROOT/"state"; state.mkdir(exist_ok=True)
    lock=(state/"queue.lock").open("a"); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=manifest(); pairs=[dict(id=f"pair_{t}_s{s}",task=t,arm="pair",seed=s) for s in SEEDS for t in TASKS]
    specs={r["id"]:r for r in jobs+pairs}
    check_inputs()
    mpath=ROOT/"manifest.json"
    frozen=dict(tasks=TASKS,training_seeds=SEEDS,arms=ARMS,training=jobs,paired_evaluations=pairs,
                max_iterations=8000,num_envs=1024,hz=50,scratch=True,bank_sizes_cube=BANKS,clips_per_pen_bank=9,
                wm="26 normalized velocity increments for S/E/M; 52 direct physical increments for B0",
                as_weight={"off":0,"on":.01},ode_fk=False,shared_velocity_frame="palm")
    if mpath.exists(): assert json.loads(mpath.read_text())==json.loads(json.dumps(frozen))
    else: atomic(mpath,frozen)
    def stamp(j):
        r=specs[j]
        return (ROOT/"runs"/j/"complete.json" if r["arm"]!="pair" else ROOT/"eval"/f"{r['task']}_s{r['seed']}"/"complete.json")
    attempts={j:0 for j in specs}; rejected=set(); active={}; stop=False
    def stop_handler(*args):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,stop_handler);signal.signal(signal.SIGINT,stop_handler)
    def event(**r):
        with (state/"events.jsonl").open("a") as f: f.write(json.dumps(dict(time=time.time(),**r))+"\n")
    uuids = selected_gpus()
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True
    ).splitlines()
    occupied = [line for line in processes if line.split(",")[0].strip() in uuids]
    if occupied:
        raise RuntimeError(f"Selected devices already have GPU processes: {occupied}")
    def snapshot(status="running"):
        complete={j for j in specs if stamp(j).is_file()}
        training_complete=sum(any((ROOT/"runs"/r["id"]).glob("train-*/verified.json")) for r in jobs)
        val=dict(status=status,pid=os.getpid(),updated=time.time(),total_training=63,training_verified=training_complete,
                 training_and_eval_complete=sum(r["id"] in complete for r in jobs),
                 paired_groups_complete=sum(r["id"] in complete for r in pairs),failed=sorted(rejected),
                 active={i:dict(job=j,pid=p.pid,started_at=t,gpu_uuid=uuids[i]) for i,(j,p,t) in active.items()})
        atomic(state/"status.json",val)
    event(event="queue_open",pid=os.getpid())
    try:
        while True:
            for gpu,(j,child,t) in list(active.items()):
                code=child.poll()
                if code is None: continue
                del active[gpu]; success=code==0 and stamp(j).is_file()
                event(event="job_exit",job=j,gpu=gpu,code=code,ok=success,wall_seconds=time.time()-t)
                if not success and attempts[j]>=2: rejected.add(j)
                if success and specs[j]["arm"]=="pair":summarize()
            if stop:
                for j,child,t in active.values():
                    if child.poll() is None: os.killpg(child.pid,signal.SIGTERM)
                for j,child,t in active.values(): child.wait()
                active.clear();snapshot("interrupted");return 2
            completed={j for j in specs if stamp(j).is_file()}
            busy={v[0] for v in active.values()}
            def ready(r):
                j=r["id"]
                if j in busy or j in completed or j in rejected:return False
                return r["arm"]!="pair" or all(make_spec(r["task"],a,r["seed"])["id"] in completed for a in ARMS)
            for gpu in range(len(uuids)):
                if gpu in active: continue
                # A ready paired report is delivered before starting the next long job.
                choices=[r for r in pairs+jobs if ready(r)]
                if not choices:continue
                r=choices[0];j=r["id"];attempts[j]+=1
                env = os.environ.copy()
                env.pop("DEX_TRY_LOCK", None)
                env.update(DEX_PRIMARY_QUEUE="1", CUDA_VISIBLE_DEVICES=uuids[gpu],PYTHONUNBUFFERED="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",TORCHINDUCTOR_COMPILE_THREADS="4")
                with (state/f"{j}.log").open("ab",buffering=0) as log:
                    child=subprocess.Popen([sys.executable,"-u",str(ROOT/"pipeline.py"),r["task"],r["arm"],str(r["seed"])],
                          cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                active[gpu]=(j,child,time.time());busy.add(j)
                event(event="start",job=j,gpu=gpu,pid=child.pid,attempt=attempts[j])
            snapshot()
            if not active: break
            time.sleep(8)
        complete=all(stamp(j).is_file() for j in specs)
        summarize();summarize(split_only=True);snapshot("complete" if complete else "needs_attention");return 0 if complete else 1
    finally:
        # If the controller itself fails unexpectedly, do not leave untracked jobs on release.
        for j,child,t in active.values():
            if child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
        for j,child,t in active.values():child.wait()
        event(event="queue_closed")
if __name__=="__main__": sys.exit(main())
