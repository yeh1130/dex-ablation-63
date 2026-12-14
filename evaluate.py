import argparse
import json
from types import SimpleNamespace
from protocol import ROOT, BANKS
from pathlib import Path

def run(task,seed,entries,out):
    from dex_supermimic.rl.dex_supermimic import benchmark,pen_benchmark
    args=SimpleNamespace(task=task,seed=seed,steps=1000,num_envs=BANKS[seed],device="cuda:0",
                         recipe_path=None,clips_root=str(ROOT/"dex_hand/src/dex_supermimic/tasks/pen_spin/data/rawdata/clips"))
    if task=="hand2-pen-spin":
        args.num_envs=9
        res=pen_benchmark.benchmark(args,entries)
    else:
        res=benchmark.benchmark(args,entries)
    assert res["task"]==task and res["seed"]==seed and len(res["initial_cases_sha256"])==64
    assert set(res["policies"])=={a for a,_ in entries}
    for actor in res["policies"].values():
        t=actor["trials"]
        assert all(len(values)==args.num_envs for values in t.values())
        assert all(0<=v<=1.00001 for v in t["raw_above_one_fraction"]+t["action_near_limit_fraction"])
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=out.with_suffix(".tmp");temp.write_text(json.dumps(res,allow_nan=False)+"\n");temp.replace(out)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task");p.add_argument("seed",type=int);p.add_argument("output",type=Path)
    p.add_argument("policies",nargs="+")
    a=p.parse_args();run(a.task,a.seed,[v.split("=",1) for v in a.policies],a.output)
