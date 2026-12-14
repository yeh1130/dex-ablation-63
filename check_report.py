"""Exercise all seven arms' report paths in an isolated temporary directory."""
import csv,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from protocol import TASKS,SEEDS,ARMS,BANKS,make_spec
import report

class TestReport(unittest.TestCase):
    def test_synthetic_only(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for task in TASKS:
                for seed in SEEDS:
                    pr=root/"eval"/f"{task}_s{seed}";pr.mkdir(parents=True)
                    (pr/"complete.json").write_text("{}")
                    data={}
                    for i,arm in enumerate(ARMS):
                        rd=root/"runs"/make_spec(task,arm,seed)["id"];rd.mkdir(parents=True)
                        (rd/"complete.json").write_text(json.dumps({"wall_seconds":10+2*seed}))
                        d=dict(return_mock=[i+seed],raw_above_one_fraction=[.2],action_near_limit_fraction=[.1],
                               numerical_failure=[False])
                        d["return"]=d.pop("return_mock")
                        if task.endswith("spin"):
                            d.update(lost_pen=[False],completed=[True],mean_shaft_error_deg=[4],mean_position_error_cm=[.2])
                        else:
                            d.update(tracked_steps=[10],dropped=[False],completed_horizon=[True],goals=[2],
                                     tracking_score=[.8],orientation_squared_error_sum_rad2=[.025])
                        data[arm]={"trials":d}
                    for bank in BANKS:(pr/f"paired_{bank}.json").write_text(json.dumps({"policies":data}))
            with patch.object(report,"ROOT",root):
                report.summarize();report.summarize(split_only=True)
            ev=root/"eval"
            self.assertTrue(json.loads((ev/"report_status.json").read_text())["complete"])
            with (ev/"per_training_seed.csv").open() as f:self.assertEqual(len(list(csv.DictReader(f))),63)
            with (ev/"as_effects_summary.csv").open() as f:
                rows=[r for r in csv.DictReader(f) if r["metric"]=="return"]
                self.assertEqual(len(rows),9)
                self.assertTrue(all(float(r["mean"])==1. and float(r["sample_sd"])==0. and r["training_seeds"]=="3" for r in rows))
            with (ev/"vs_dex52_summary.csv").open() as f:self.assertEqual(sum(r["metric"]=="return" for r in csv.DictReader(f)),18)
            with (ev/"as_interactions_summary.csv").open() as f:self.assertTrue(all(float(r["mean"])==0 for r in csv.DictReader(f) if r["metric"]=="return"))
if __name__=="__main__":unittest.main()
