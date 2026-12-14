"""Read-only progress for the entire shared campaign."""
import json,re,time
from pathlib import Path
from datetime import datetime,timezone,timedelta
R=Path(__file__).resolve().parent
def tail(path,n=144000):
    with path.open("rb") as f:
        f.seek(0,2); f.seek(max(0,f.tell()-n)); return f.read().decode(errors="replace")
def main():
    s=json.loads((R/"state/status.json").read_text()); when=datetime.fromtimestamp(s["updated"],timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    print(f"{when}  {s['status']}  训练通过 {s['training_verified']}/63  训练及评测完成 {s['training_and_eval_complete']}/63  已配对 {s['paired_groups_complete']}/9  失败 {len(s['failed'])}")
    if s['failed']:print("失败任务",s['failed'])
    secondary=R/"state/two5090"
    lanes=[json.loads(p.read_text()) for p in sorted(secondary.glob("lane[01].json"))]
    extra={v["job"] for v in lanes if v["phase"]=="pipeline"}
    def show(host,gpu,job,contended=False):
        d=R/"runs"/job; ph="配对评测";progress=""
        if (d/"stage.json").exists():
            st=json.loads((d/"stage.json").read_text());ph=st["phase"]
            logs=sorted(d.glob("training*.log"),key=lambda x:x.stat().st_mtime)
            if logs and ph=="training":
                matches=re.findall(r"^Iteration [^\n]*",tail(logs[-1]),re.M)
                progress=matches[-1] if matches else "等待第一条迭代日志"
            if ph=="evaluation":progress="bank "+str(st["bank"])
        if contended: ph="跨机协调";progress="共享锁只允许一个执行进程"
        print(f"{host} GPU {gpu}  {job:29}  {ph:12}  {progress}")
    for gpu,v in sorted(s["active"].items()):
        requested = v["job"]
        try:
            note = json.loads((R/"state"/f"dispatch_{v['pid']}.json").read_text())
        except FileNotFoundError:
            note = {}
        if note.get("requested") == requested and note.get("gpu") == v["gpu_uuid"]:
            show("primary", gpu, note["actual"])
        else:
            show("primary", gpu, requested, requested in extra)
    for lane in lanes:
        if lane["phase"]=="pipeline":
            show("secondary",lane["gpu"],lane["job"])
        else:
            print("secondary GPU", lane["gpu"], lane["phase"], "exit", lane.get("returncode"))
if __name__=="__main__":main()
