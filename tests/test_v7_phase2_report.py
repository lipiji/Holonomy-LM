"""Phase 2 communicates same-trajectory geometry and aligned rank comparisons."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import v7_phase2_report as report
finally:
    sys.path.pop(0)


def _trial(folder, step=380, reason="replayed", source="/step380", loss=5):
    folder.mkdir()
    info = dict(reason=reason, step=step, world_size=2, diag_replay=source, scope="gamma",
                mask="clean" if folder.name == "clean" else "3:20")
    (folder / "phase2_summary.json").write_text(json.dumps(info))
    for r in range(2):
        site = dict(ftle=0.001 if r else 0.02, sample=r, t=9)
        layer = dict(layer=3, micro=0, location={"adjoint": [r, 9, 20]}, max_abs={"adjoint": 2+r},
                     at_adjoint=site, ftle={"max": 0.3},
                     blocks=[dict(n=20, adjoint_max=2+r, at_adjoint=site)])
        row = dict(**info, rank=r, layers=[layer], ce_loss=loss+r, grad_norm_fp64=4.0)
        if not r:
            row["layer_updates"] = {"L3": {"relative_update": 0.02}}
        (folder / f"metrics.rank{r}.jsonl").write_text(json.dumps(row) + "\n")


def test_replay_pairs_same_source_and_peak_trajectory(tmp_path):
    _trial(tmp_path / "clean")
    _trial(tmp_path / "L3_n20", loss=4)
    _trial(tmp_path / "L3_n20__L7_n23", source="/other")
    report.write_report(tmp_path, replay=True)
    out = json.loads((tmp_path / "summary.json").read_text())
    branch = out["runs"]["L3_n20"]["steps"][0]
    assert branch["ce"] == 4.5 and branch["delta_ce"] == -1
    assert branch["peak"]["rank"] == 1 and branch["peak"]["ftle"] == 0.001
    assert branch["blocks"]["3:20"]["at_adjoint"]["sample"] == 1
    assert branch["layer_updates"]["L3"]["relative_update"] == 0.02
    stale = out["runs"]["L3_n20__L7_n23"]
    assert stale["status"] == "unpaired" and "delta_ce" not in stale["steps"][0]
    assert "unpaired" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_training_uses_archived_controls_without_retraining(tmp_path):
    _trial(tmp_path / "gamma", step=2200, reason="complete")
    _trial(tmp_path / "feedback", reason="nonfinite")
    data = dict(checkpoint_step=2200, ood_ppls={"1024": 43.21})
    (tmp_path / "gamma/eval_disjoint_id64.json").write_text(json.dumps(data))
    out = report.write_report(tmp_path)
    assert out["runs"]["feedback"]["status"] == "nonfinite"
    assert out["runs"]["feedback"]["steps"] == []
    assert out["ppl"]["gamma"]["disjoint_id64"]["1024"] == 43.21
    assert out["ppl"]["A"]["disjoint_id64"]["1024"] == 46.189
    assert out["ppl"]["B"]["zeroshot_wiki128"]["4096"] > 0
    archived = out["runs"]["C-Exact"]["steps"][-2]
    assert archived["step"] == 380 and archived["peak"]["ftle"] == 0.012071977941030931
    assert "Nonfinite" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_report_does_not_average_partial_rank_sets(tmp_path):
    _trial(tmp_path / "clean")
    (tmp_path / "clean/metrics.rank1.jsonl").write_text("{")
    clean = report.write_report(tmp_path, replay=True)["runs"]["clean"]
    assert clean["status"] == "incomplete" and not clean["steps"]
