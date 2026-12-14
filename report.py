"""Descriptive statistics use training seeds as replicates and preserve per-trial data."""
import csv, json, math, statistics
from collections import defaultdict
from protocol import ROOT,ARMS,TASKS,SEEDS,BANKS,make_spec
from pipeline import atomic
from pathlib import Path
def mean(values):return statistics.fmean(values) if values else None
def write_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    t=path.with_suffix(".tmp")
    with t.open("w",newline="") as f:
        if rows:
            w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
    t.replace(path)
def summarize(split_only=False):
    root=ROOT/"eval"; root.mkdir(exist_ok=True)
    per=[]; differences=[]
    for task in TASKS:
        for seed in SEEDS:
            folder=root/f"{task}_s{seed}"
            if not (folder/"complete.json").is_file():continue
            data=[json.loads((folder/f"paired_{s}.json").read_text()) for s in BANKS]
            scores={}
            for arm in ARMS:
                t=defaultdict(list)
                for bank in data:
                    for k,vs in bank["policies"][arm]["trials"].items(): t[k]+=vs
                r={"return":mean(t["return"]),"raw_above_one_fraction":mean(t["raw_above_one_fraction"]),
                   "action_near_limit_fraction":mean(t["action_near_limit_fraction"])}
                if task.endswith("pen-spin"):
                    r.update(failed=sum(x or y for x,y in zip(t["lost_pen"],t["numerical_failure"])),completed=sum(t["completed"]),
                             shaft_error_deg=mean([v for v in t["mean_shaft_error_deg"] if v is not None]),
                             position_error_cm=mean([v for v in t["mean_position_error_cm"] if v is not None]),
                             lost_pen=sum(t["lost_pen"]),numerical_failure=sum(t["numerical_failure"]))
                else:
                    n=sum(t["tracked_steps"])
                    r.update(failed=sum(x or y for x,y in zip(t["dropped"],t["numerical_failure"])),
                             completed=sum(t["completed_horizon"]),dropped=sum(t["dropped"]),
                             numerical_failure=sum(t["numerical_failure"]),goals_per_trial=mean(t["goals"]),
                             tracking_score=mean(t["tracking_score"]),orientation_rmse_deg=math.degrees(math.sqrt(sum(t["orientation_squared_error_sum_rad2"])/n)) if n else None)
                job=json.loads((ROOT/"runs"/make_spec(task,arm,seed)["id"]/"complete.json").read_text())
                r["training_hours"]=job["wall_seconds"]/3600
                scores[arm]=r;per.append(dict(task=task,seed=seed,arm=arm,n_trials=len(t["return"]),**r))
            comparisons=[]
            for level in ("0","1"):
                comparisons += [("integrator",x+level,y+level) for x,y in (("E","S"),("M","S"),("M","E"))]
            comparisons += [("AS",a+"1",a+"0") for a in "SEM"]+[("Dex",a,"B0") for a in ARMS if a!="B0"]
            for kind,method,ref in comparisons:
                for k,v in scores[method].items():
                    if v is not None and scores[ref][k] is not None:
                        differences.append(dict(task=task,seed=seed,comparison=kind,method=method,reference=ref,metric=k,difference=v-scores[ref][k]))
    def group(records,keys,target):
        grouped=defaultdict(list)
        for r in records: grouped[tuple(r[k] for k in keys)].append(r[target])
        return [dict(zip(keys,key),training_seeds=len(x),mean=mean(x),sample_sd=statistics.stdev(x) if len(x)>1 else None)
                for key,x in grouped.items()]
    group_keys=["task","comparison","method","reference","metric"]
    if split_only:
        for key,filename in (("integrator","integrators"),("AS","as_effects"),("Dex","vs_dex52")):
            subset=[r for r in differences if r["comparison"]==key]
            write_csv(root/(filename+"_by_seed.csv"),subset)
            write_csv(root/(filename+"_summary.csv"),group(subset,group_keys,"difference"))
        gains={(r["task"],r["seed"],r["method"][0],r["metric"]):r["difference"] for r in differences if r["comparison"]=="AS"}
        interactions=[]
        for (task,seed,method,metric),g in gains.items():
            for m,ref in (("M","S"),("M","E"),("E","S")):
                other=gains.get((task,seed,ref,metric))
                if method==m and other is not None:
                    interactions.append(dict(task=task,seed=seed,comparison="AS interaction",method=m,reference=ref,metric=metric,difference=g-other))
        write_csv(root/"as_interactions_by_seed.csv",interactions)
        write_csv(root/"as_interactions_summary.csv",group(interactions,group_keys,"difference"))
        return
    write_csv(root/"per_training_seed.csv",per);write_csv(root/"paired_differences.csv",differences)
    write_csv(root/"paired_summary.csv",group(differences,group_keys,"difference"))
    long=[dict(task=r["task"],arm=r["arm"],metric=k,value=v) for r in per for k,v in r.items() if k not in ("task","seed","arm","n_trials") and v is not None]
    write_csv(root/"method_summary.csv",group(long,["task","arm","metric"],"value"))
    atomic(root/"report_status.json",dict(complete=len(per)==63,paired_training_runs=len(per),expected=63))
if __name__ == "__main__":
    summarize()
    summarize(split_only=True)
