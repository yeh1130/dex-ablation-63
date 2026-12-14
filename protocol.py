"""Frozen run identities and simulator evaluation cases."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
TASKS=("hand1-reorient","hand2-reorient","hand2-pen-spin")
ARMS=("S0","S1","E0","E1","M0","M1","B0")
SEEDS=(42,43,44)
BANKS={71:54,72:53,73:53}
HAND2_REFERENCE = ROOT/"references"/"model_hand2_reorient_8000.pt"
HAND2_SHA = "269144cc63858d04730f89a856ccadbc9a8a9a7a7961a21f993ff5aee03f1497"
def make_spec(task,arm,seed):
    row=dict(id=f"{task}_{arm}_s{seed}",task=task,arm=arm,seed=seed)
    if task=="hand2-reorient":
        row.update(wm_input_dim=193,layout_reference_sha256=HAND2_SHA)
    return row
def manifest():
    # Interleave tasks and methods, with a complete paired seed before the next.
    orders=(("S0","M0","B0","E1","S1","M1","E0"),
            ("E0","B0","S1","M1","E1","M0","S0"),
            ("M1","S1","E0","B0","M0","E1","S0"))
    rows=[make_spec(task,orders[t][i],seed) for seed in SEEDS for i in range(7) for t,task in enumerate(TASKS)]
    rows[3],rows[4]=rows[4],rows[3]
    assert len(rows)==len({r["id"] for r in rows})==63
    return rows
