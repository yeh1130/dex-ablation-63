"""Run exactly one fresh Dex ablation in a fixed folder."""
import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from dex_supermimic.rl.dex_supermimic.config import DexSuperMimicCfg
from dex_supermimic.rl.dex_supermimic.cli import train_config
from protocol import HAND2_REFERENCE, HAND2_SHA
import torch

def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["hand1-reorient","hand2-reorient","hand2-pen-spin"])
    p.add_argument("arm", choices=["B0","S0","S1","E0","E1","M0","M1"])
    p.add_argument("seed", type=int)
    p.add_argument("folder", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    opts = dict(task=a.task, seed=a.seed, world_model="delta" if a.arm=="B0" else "ode",
                ode_solver=dict(B="euler",S="gencoord",E="euler",M="midpoint")[a.arm[0]],
                ode_fk=False, ode_velocity_frame="palm", saturation_weight=.01 if a.arm.endswith("1") else 0.,
                saturation_threshold=1., actor_anchor_weight=0., log_interval=50, save_interval=2000)
    if a.task=="hand2-reorient":
        # Layout-only import uses meta tensors in the runner. Random initialization is retained.
        opts["layout_checkpoint"]=str(HAND2_REFERENCE)
    if a.task=="hand2-pen-spin":
        opts["clips_root"]=str(ROOT/"dex_hand/src/dex_supermimic/tasks/pen_spin/data/rawdata/clips")
    if a.smoke:
        opts.update(num_envs=32, max_iterations=2, buffer_steps=48, warmup_steps=12, wm_only_iters=0,
                    wm_window=3, wm_batches=1, wm_batch=32, pi_batch=16, wm_hidden=(64,64), horizon=3,
                    max_horizon=3, critic_epochs=1, critic_minibatches=1, failure_warmup_iters=0,
                    compile=False, compile_policy=False, log_interval=1, save_interval=2)
    cfg = DexSuperMimicCfg(**opts)
    a.folder.mkdir(parents=True, exist_ok=True)
    if (a.folder/"model_final.pt").exists() or (a.folder/"config.json").exists():
        raise FileExistsError(f"Refusing to overwrite {a.folder}")
    t=time.monotonic()
    def check_hand2(runner):
        import hashlib
        with HAND2_REFERENCE.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest()==HAND2_SHA
        expected=[("geom_friction",66),("actuator_kp_ratios",20),("actuator_kd_ratios",20)]
        assert list(runner.reader.context_names)==expected
        assert (runner.wm.net[0].in_features,runner.dynamics_dim,runner.context_dim,
                runner.critic.net[0].in_features,runner.actor.net[0].in_features)==(193,173,268,268,207)
        assert runner.wm.transition_dim==(52 if a.arm=="B0" else 26)
        assert cfg.ode_fk is False and cfg.ode_velocity_frame=="palm"
        assert runner.iteration==runner.sim_steps==0 and not any((cfg.checkpoint,cfg.model_checkpoint,cfg.transfer_checkpoint))
        assert all(not o.state for o in runner.optimizers.values())
        audit=dict(task=a.task,arm=a.arm,seed=a.seed,source=str(HAND2_REFERENCE),sha256=HAND2_SHA,
                   wm_dim=193,wm_first_layer=list(runner.wm.net[0].weight.shape),context=expected,
                   actor_dim=207,critic_dim=268,physical_head=runner.wm.transition_dim,
                   contacts=runner.contact_dim,step=runner.iteration,replay_transitions=runner.sim_steps,
                   empty_optimizers=True,initialization="scratch",mode="layout_only")
        (a.folder/"initial_layout_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    train_config(cfg, folder=a.folder,check_initial_layout=check_hand2 if a.task=="hand2-reorient" else None)
    ck=torch.load(a.folder/"model_final.pt",weights_only=False,map_location="cpu")
    layout=json.loads((a.folder/"input_layout.json").read_text())
    expected_steps=cfg.num_envs*(cfg.warmup_steps+int(cfg.max_iterations/cfg.utd))
    assert ck["iteration"]==cfg.max_iterations and ck["sim_steps"]==expected_steps,(ck["iteration"],ck["sim_steps"],expected_steps)
    assert layout["continuous_output_dim"]==(52 if a.arm=="B0" else 26)
    assert layout["wm_input_dim"]==layout["dynamics_input_dim"]+20
    if a.task=="hand2-reorient":
        assert ck["modules"]["wm"]["net.0.weight"].shape[1]==layout["wm_input_dim"]==193
        assert ck["config"]["layout_checkpoint"]==str(HAND2_REFERENCE)
    if a.arm.startswith("S"):
        assert layout["gencoord_c"]==(layout["decimation"]+1)/(2*layout["decimation"])
    for mod,weights in ck["modules"].items():
        assert all(bool(v.isfinite().all()) for v in weights.values() if v.is_floating_point()),mod
    result=dict(task=a.task,arm=a.arm,seed=a.seed,iterations=ck["iteration"],sim_steps=ck["sim_steps"],
                wall_seconds=round(time.monotonic()-t,2),device=os.environ.get("CUDA_VISIBLE_DEVICES"),
                input_dim=layout["wm_input_dim"],physical_head=layout["continuous_output_dim"],decimation=layout["decimation"],gencoord_c=layout["gencoord_c"])
    if a.task=="hand2-reorient":
        result.update(layout_reference_sha256=HAND2_SHA,initialization="scratch")
    tmp=a.folder/"verified.tmp"
    tmp.write_text(json.dumps(result,indent=2)+"\n"); tmp.replace(a.folder/"verified.json")
    print(result,flush=True)
if __name__=="__main__":
    main()
