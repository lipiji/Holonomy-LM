"""Human-readable views of the per-prefix and per-block paired results."""

from __future__ import annotations

import csv
from pathlib import Path


def _fmt(value):
    return "—" if value is None else f"{value:.5g}"


def _table(columns, values):
    return ["|" + "|".join(columns) + "|", "|" + "---|" * len(columns),
            *("|" + "|".join(_fmt(v) if isinstance(v, float) or v is None else str(v)
                             for v in row) + "|" for row in values), ""]


def _flat(run, row):
    info = run["info"]
    out = dict(scope=info["scope"], step=info["step"], layer=row["layer"], block=row["block"],
               length=row["length"], samples=row["samples"], ranks=",".join(map(str, run["ranks"])))
    for name, summary in row["stats"].items():
        for stat, value in summary.items():
            out[f"{name}_{stat}"] = value
    for key in ("shuffle_block_p95", "upper_tail", "direct_shuffle_block_p95", "direct_upper_tail"):
        out[key] = row[key]
    for key in ("rank", "micro", "sample", "ftle", "cross_mean", "delta_ftle", "direct_delta_ftle"):
        out[f"peak_{key}"] = row["peak"][key]
    return out


def write_overview(root: Path, runs):
    """Summarize all blocks, with a compact view for the preselected head-5 contrasts."""
    records = [_flat(run, row) for run in runs for row in run["blocks"]]
    columns = list(dict.fromkeys(k for r in records for k in r))
    with (root / "blocks.csv.tmp").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    (root / "blocks.csv.tmp").replace(root / "blocks.csv")
    opts = runs[0]["options"]
    lines = [
        "# V7 标架动力学离线分析", "",
        f"每个前缀使用 {opts['shuffles']} 次重排，随机种子为 {opts['seed']}。只重排沿已观测轨迹构造的完整切映射。",
        "Δ 表示原序减重排均值。各条轨迹等权，方向未定义的配对不参与相应方向均值。"
        "所有层、旋转块和前缀的统计见 [blocks.csv](blocks.csv)。", "",
        "## 检查点与重建核对", "",
        "参考误差比较共同标架原序 FTLE 和训练诊断函数的 FTLE。标架误差覆盖所有前缀。训练误差比较重放与原日志逐块最大 FTLE。"
        "缺少匹配的训练日志时留空。各目录内的 summary.json 保留原始配置、有效样本数、峰值位置和每次重排的块均值。", "",
    ]
    lines += _table(["组", "步", "rank", "后端", "参考误差上限", "标架误差上限", "匹配块数", "训练误差上限", "明细"],
                    ([r["info"]["scope"], r["info"]["step"], ",".join(map(str, r["ranks"])),
                      "Triton" if r["info"]["triton"] else str(r["info"]["device"]),
                      r["reference_max_error"], max(b["stats"]["frame_abs_error"]["max"] for b in r["blocks"]),
                      r["matched_blocks"], r["training_max_error"],
                      f"[{r['directory']}](./{r['directory']}/summary.json)"] for r in runs))
    if any(r["info"]["device"].split(":")[0] != r["info"]["source_device"]
           or (r["training_max_error"] or 0) > 1e-5 for r in runs):
        lines += ["**注意**　存在后端变化或与训练日志相差超过 1e-5 的 FTLE。"
                  "请核对计算精度和原始观测，再解释该轨迹。", ""]
    selected, full, peaks = [], [], []
    for run in runs:
        info = run["info"]
        for row in run["blocks"]:
            layer, block = row["layer"], row["block"]
            if info["blocks"] == 24 and (layer, block) not in ((3, 20), (3, 21), (7, 22), (7, 23)):
                continue
            s = {k: v["mean"] for k, v in row["stats"].items()}
            label = [info["scope"], info["step"], f"L{layer} n{block}"]
            if row["length"] == info["seq_len"]:
                peak = row["peak"]
                peaks.append([*label, f"{peak['rank']}/{peak['micro']}/{peak['sample']}",
                              peak["mean_log_sigma"], peak["ftle"], peak["rho"], peak["cross_mean"],
                              peak["delta_cross"], peak["delta_ftle"], peak["direct_delta_ftle"]])
                full.append([*label, s["u_mean"], s["p_mean"], s["gen_mean"], s["gamma_small_fraction"],
                             s["gamma_effective_fraction"], s["cross_product_norm_mean"], s["cross_weighted"],
                             s["cross_paired"], s["shuffle_cross_paired"], s["delta_cross"],
                             row["stats"]["delta_cross"]["n"]])
            selected.append([*label, row["length"], row["samples"], s["ftle"], s["shuffle_ftle_mean"],
                             s["delta_ftle"], s["delta_log_gain"], row["shuffle_block_p95"],
                             row["upper_tail"], s["direct_shuffle_ftle_mean"], s["direct_delta_ftle"],
                             row["direct_upper_tail"], row["peak"]["ftle"]])
    lines += ["## 整段方向与反馈", "",
              f"小 γ 指 |γ| ≤ {opts['gamma_eps']:g} 的 token 比例。有效占比越小表示绝对反馈越集中。"
              "乘积范数为相邻两步秩一项乘积的 Frobenius 范数。R 为该乘积迹的归一化值，加权 R 以相邻 κ 之积为权重。"
              "原序 R、重排 R 和 ΔR 只用两边均有有效数据的轨迹。", ""]
    lines += _table(["组", "步", "块", "cos u", "cos p", "cos gen", "小 γ", "有效占比", "乘积范数", "加权 R",
                     "原序 R", "重排 R", "ΔR", "配对数"], full)
    lines += ["## 整段 FTLE 最高的轨迹", "",
              "每行的原序、交叉项和两种重排差值来自同一条轨迹。ρ 为 FTLE 除以平均单步 log σ。"
              "选取峰值会放大极端结果，判断整体顺序效应请结合下一表的全样本均值。", ""]
    lines += _table(["组", "步", "块", "rank/微批/样本", "平均 log σ", "FTLE", "ρ", "R", "ΔR",
                     "共同标架 ΔFTLE", "直接 ΔFTLE"], peaks)
    lines += ["## 各前缀的时间顺序对照", "",
              "各列报告每步 FTLE 均值。共同标架重排固定旋转输运后的映射，直接重排保留原始 D 中的旋转。"
              "两种重排使用同一批时间索引，Δlog 增益等于前缀长度乘共同标架 ΔFTLE。"
              "P95 按每次重排的块均值计算，尾比按加一法统计重排均值达到原序的比例，未做多重比较校正。"
              "峰值仅描述原序极端样本。", ""]
    lines += _table(["组", "步", "块", "前缀", "轨迹数", "原序", "共同标架重排", "ΔFTLE", "Δlog 增益",
                     "重排 P95", "尾比", "直接重排", "直接 ΔFTLE", "直接尾比", "原序峰值"], selected)
    tmp = root / "summary.md.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(root / "summary.md")
