"""Rebuild the cross-stage Markdown report's charts and summary, from the repo root.

Requires numpy, matplotlib and a CJK font. First collect val.npz with
env/e2e/physical_brief_data.py on the NAVSIM server. Copy that file, Gate A's
anchor_val.npz and the historical V2-A all64_pdm_table.npz to the same paths locally.
"""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, FancyBboxPatch, Patch, Polygon, Rectangle
import numpy as np

E = Path("eval_results/e2e")
OUT = E / "physical_planning_brief"
FIG = Path("figure/e2e/physical_planning_brief")
V3 = E / "navsim_v3_potential/navtest"
V2 = Path("eval_results/navsim/v2a")
A = Path("work_dirs/e2e/navsim_v4_kinematic/gate_a")
FB = Path("eval_results/fb_mmp/step5_fixed/attribution")
DARK, MUTED, GRID = "#132E43", "#526B7B", "#DCE6EC"
BLUE, TEAL, RED, GOLD, GREY = "#225BA6", "#087E74", "#C14332", "#E89332", "#7D91A8"
COLORS = (GREY, BLUE, TEAL)
SPEEDS = ["<0.5", "0.5–5", "5–10", "≥10"]
CASES = ("8921a96797395772", "3e51c079734f53a0")
EQ = np.testing.assert_array_equal


def load(path):
    with np.load(path) as d:
        return dict(d)


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def slices(speed):
    idx = np.searchsorted([.5, 5., 10.], speed, side="right")
    return {"all": speed >= 0, **{k: idx == j for j, k in enumerate(SPEEDS)}}


def paired_ci(delta, logs):
    # Same log-level resampling convention as the V3-A delivery.
    unique, inv = np.unique(logs, return_inverse=True)
    pick = np.random.default_rng(0).integers(len(unique), size=(5000, len(unique)))
    boot = np.bincount(inv, weights=delta)[pick].sum(1) / np.bincount(inv)[pick].sum(1)
    return [float(delta.mean()), *np.quantile(boot, [.025, .975]).tolist()]


def navtest():
    paired = load(V3 / "paired.npz")
    meta = load(E / "navsim_depth_scorer/navtest_metadata.npz")
    EQ(meta["tokens"], paired["tokens"])
    EQ(meta["log_names"], paired["log_names"])
    tokens = meta["tokens"]
    data = load(V2 / "final_ema_pdms_raw/all64_pdm_table.npz")
    assert len(tokens) == len(set(tokens)) == len(set(data["tokens"])) == 12146
    order = {t: i for i, t in enumerate(data["tokens"])}
    ix = [order[t] for t in tokens]
    EQ(data["logs"][ix], paired["log_names"])
    np.testing.assert_allclose(data["ego_speed"][ix], paired["speed"], atol=1e-6, rtol=0)
    # Historical V2-A table stores TTC before EP. Normalize once to the v3 order.
    m = data["metrics"][ix][..., [0, 1, 3, 2, 4, 5, 6]].astype(float)
    EQ(paired["names"], ["NC", "DAC", "EP", "TTC", "Comfort", "DDC", "PDMS"])
    xy = data["poses64"][ix, ..., :2].astype(float)
    nc, dac, ttc, ep, com = np.moveaxis(1 / (1 + np.exp(-data["z_safe"][ix].astype(float))), -1, 0)
    im = data["z_im"][ix].astype(float)
    im -= np.logaddexp.reduce(im, axis=1, keepdims=True)
    expected = (np.log(nc+1e-6) + np.log(dac+1e-6) + np.log((5*ep+5*ttc+2*com)/12+1e-6)
                + .01*im + .2*np.minimum(im+4, 0))
    cal = V2 / "final_ema_pdms_calibrated"
    by_token = {j["token"]: j for j in map(json.loads, (cal / "trajectories_by_token.jsonl").read_text().splitlines())}
    picks = dict(legacy=data["selected"][ix], expected=expected.argmax(1),
                 calibrated=np.array([by_token[t]["selected"] for t in tokens]), oracle=m[..., 6].argmax(1))
    rows = np.arange(len(tokens))
    tables = {}
    for key, idx in picks.items():
        z = m[rows, idx]
        ade = np.linalg.norm(xy[rows, idx] - meta["target"][..., :2], axis=-1).mean(1)
        tables[key] = np.column_stack([z, ade])
    for name, p in [("legacy", V2 / "final_ema_pdms_raw/navtest_merged.csv"),
                    ("calibrated", cal / "navtest_calibrated_pdms.csv")]:
        with p.open() as f:
            reader = csv.reader(f)
            next(reader)
            official = {r[0]: [float(x) for x in r[2:]] for r in reader}
        np.testing.assert_allclose(tables[name][:, :7], [official[t] for t in tokens], atol=1e-6, rtol=0)
    for j, key in enumerate(paired["methods"]):
        tables[key] = np.column_stack([paired["metrics"][j], paired["ade_m"][j]])
    result = {k: {key: describe(v[mask]) for key, v in tables.items()}
              for k, mask in slices(paired["speed"]).items()}
    for name in ("default", "adapted"):
        result[name + "_vs_expected"] = {
            var: paired_ci(tables[name][:, j] - tables["expected"][:, j], paired["log_names"])
            for j, var in ((6, "PDMS"), (7, "ADE"))}
    result["candidate_rates"] = {}
    for name, path in [("v2a", None), ("depth", E / "navsim_depth_scorer/depth_all64.npz"),
                       ("v3", V3 / "v3_all64.npz")]:
        if path is None:
            metrics = m
        else:
            with np.load(path) as raw:
                EQ(raw["tokens"], tokens)
                metrics = raw["metrics"]
        score = metrics[..., 6]
        result["candidate_rates"][name] = dict(zero=float((score == 0).mean()),
                                               oracle=float(score.max(1).mean(dtype=float)))
    return result


def describe(z):
    return dict(n=len(z), zeros=int((z[:, 6] == 0).sum()), **dict(zip(
        ["NC", "DAC", "EP", "TTC", "Comfort", "DDC", "PDMS", "ADE"], z.mean(0, dtype=float).tolist())))


def validation(data):
    result = {}
    for key, mask in slices(np.linalg.norm(data["velocity"].astype(float), axis=1)).items():
        stats = {k: describe(data[k][mask]) for k in ("native", "listwise", "list_oof", "v3", "v3_oof")}
        for model in "depth", "v3":
            count = data[model + "_events"][mask].sum(0)
            stats[model + "_candidates"] = dict(events=count.tolist(), zero=count.sum() / (64 * mask.sum()),
                                              oracle=data[model + "_oracle"][mask].mean(dtype=float))
        for k in ("native", "listwise", "list_oof", "v3", "v3_oof"):
            oracle = data["v3_oracle" if k.startswith("v3") else "depth_oracle"][mask].astype(float)
            selected = data[k][mask, 6].astype(float)
            gap = oracle - selected
            assert (gap >= 0).all()
            zero_gain = np.where(selected == 0, gap, 0).mean()
            stats[k]["gap"] = dict(zero=zero_gain, nonzero=gap.mean()-zero_gain,
                                   zero_only_ceiling=selected.mean()+zero_gain,
                                   zero_with_good_option=int(((selected == 0) & (oracle > .9)).sum()))
        result[key] = stats
    EQ(result["all"]["v3_candidates"]["events"], [121164, 30501, 6441, 0])
    assert result["all"]["v3"]["zeros"] == 770
    return result


def tracking(data, gate):
    meta = read(A / "summary.json")
    assert sha(A / "anchor_val.npz") == meta["trace_sha256"]
    for key in ("indices", "tokens"):
        EQ(data[key], gate[key])
    groups = {"static": gate["traces"][:, 1], "v3": data["traces"], "control": gate["traces"][:, 0]}
    out = {}
    for k, x in groups.items():
        out[k] = {label: np.quantile(values, [.5, .9, .95, .99]).tolist() for label, values in
                  [("position", x[..., 0]), ("max_lat", x[..., 1].max(-1)), ("future", x[..., 1:, 0])]}
        if k == "v3":
            continue
        np.testing.assert_allclose(out[k]["position"][:3],
                                   [meta["tracking"][k]["all"]["pos_err"][p] for p in ("p50", "p90", "p95")])
        for key, mask in slices(np.linalg.norm(gate["speed"].astype(float), axis=1)).items():
            dist = gate[k][mask].min(axis=1)
            out[k][key] = dict(minADE=dist.mean(dtype=float), within_1m=float((dist <= 1).mean()))
            np.testing.assert_allclose(out[k][key]["minADE"], meta["coverage"][k][key.replace("–", "-").replace("≥", ">=")]["minADE"])
    return out, groups


def style():
    cjk = next(k for k in ("Droid Sans Fallback", "Noto Sans CJK SC", "Noto Sans CJK JP", "SimHei")
               if k in font_manager.get_font_names())
    plt.rcParams.update({"font.family": ["DejaVu Sans", cjk], "font.size": 12,
                         "text.color": DARK, "axes.labelcolor": MUTED, "axes.titlecolor": DARK,
                         "axes.titlepad": 13, "axes.titlesize": 14, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": GRID, "axes.axisbelow": True,
                         "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0,
                         "ytick.major.size": 0, "grid.color": GRID, "legend.frameon": False,
                         "figure.facecolor": "white", "axes.facecolor": "white"})


def save(fig, stem):
    fig.savefig(FIG / (stem + ".png"), dpi=158, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def overview(test):
    fig = plt.figure(figsize=(13, 6))
    layout = fig.add_gridspec(2, 3, height_ratios=[1, 1.95], width_ratios=[1.6, 1, 1], hspace=.48, wspace=.24)
    top = fig.add_subplot(layout[0, :])
    top.axis("off")
    top.set(xlim=(0, 4), ylim=(0, 1))
    phases = [("1   堵捷径", "FB-MMP", "换图检验视觉贡献"),
              ("2   查打分", "V2-A  /  Listwise", "同帧比较 64 条候选"),
              ("3   用势场替代语义头", "V3-A", "学习道路与障碍物净距"),
              ("4   用控制量抑制蟹行", "V4", "从实测初速积分轨迹")]
    for i, (title, method, aim) in enumerate(phases):
        col = [MUTED, BLUE, TEAL, DARK][i]
        top.add_patch(Rectangle((i+.02, .04), .95, .95, color=col, alpha=.075))
        top.plot([i+.02, i+.97], [.99, .99], lw=3, color=col)
        for y, s, size in [(.77, title, 14), (.47, method, 12), (.18, aim, 12)]:
            top.text(i+.495, y, s, va="center", ha="center", color=col, fontsize=size)
    keys = ["expected", "depth", "listwise_v1", "default", "adapted"]
    labels = ["V2-A 默认", "Depth 原生", "Listwise v1", "V3-A 默认", "V3-A 适配"]
    colors = [GREY, BLUE, BLUE, TEAL, TEAL]
    gen = ["v2a", "depth", "depth", "v3", "v3"]
    for j, title in enumerate(["选轨 PDMS 与同组 Oracle", "选轨 ADE（m）", "候选零分率（%）"]):
        ax = fig.add_subplot(layout[1, j])
        ax.set_title(title, loc="left")
        ax.set(yticks=range(5), yticklabels=labels if j == 0 else [], ylim=(4.55, -.55))
        ax.set_xlim(*[(.854, 1.015), (0, 2.85), (0, 22)][j])
        ax.grid(axis="x")
        for y, (key, c, g) in enumerate(zip(keys, colors, gen)):
            chosen = test["all"][key]
            pop = test["candidate_rates"][g]
            if j == 0:
                x, v = chosen["PDMS"], pop["oracle"]
                ax.plot([x, v], [y, y], color=GRID, lw=2)
                ax.scatter(x, y, s=64, color=c, zorder=3)
                ax.scatter(v, y, marker="D", s=42, facecolor="white", edgecolor=c, lw=2, zorder=3)
                ax.text(x+.005, y, f"{x:.4f}", va="center", color=c, fontsize=11)
                ax.text(v-.005, y, f"{v:.4f}", va="center", ha="right", color=MUTED, fontsize=11)
            else:
                x = chosen["ADE"] if j == 1 else pop["zero"]*100
                ax.barh(y, x, height=.43, color=c)
                ax.text(x+(.07 if j == 1 else .6), y, f"{x:.3f}" if j == 1 else f"{x:.2f}", va="center", fontsize=11)
        if j == 0:
            ax.set_xticks([.86, .90, .94, .98])
    save(fig, "overview")


def latent_shaping():
    """Two training objectives. Solid forward paths, feedback and a future input."""
    fig, ax = plt.subplots(figsize=(14, 5.95))
    fig.subplots_adjust(left=.02, bottom=.02, right=.98, top=.98)
    ax.set(xlim=(0, 14), ylim=(0, 6.2))
    ax.axis("off")

    def box(x, y, w, h, label, color, fill="white", dashed=False):
        ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=.018,rounding_size=.11",
                                    facecolor=fill, edgecolor=color, lw=1.4, linestyle="--" if dashed else "-"))
        ax.text(x, y, label, color="white" if fill == color else color,
                ha="center", va="center", fontsize=13, linespacing=1.34)

    def arrow(start, end, color, dashed=False):
        ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8,
                    mutation_scale=15, linestyle=(0, (4, 3)) if dashed else "-", shrinkA=1, shrinkB=1))

    for i, (y, col, bg, title, objective, out, note) in enumerate([
        (4.04, BLUE, "#F0F5FC", "语义辅助头", "3D 检测  /  语义分割损失", "规划头 → 轨迹航点",
         "依赖类别标注，词表外障碍可能被视为背景"),
        (1.02, TEAL, "#EDF8F5", "连续物理监督", "道路与障碍物净距势场", "控制序列 → 积分轨迹",
         "V3-A 约束全部候选，V4 再通过运动学积分反传")]):
        ax.add_patch(Rectangle((.02, y-.72), 13.96, 2.78, fc=bg, ec="none"))
        ax.text(.38, y+1.40, title, color=col, va="center", fontsize=16)
        box(1.60, y, 2.37, .85, "多目图像", MUTED)
        box(5.35, y, 2.91, .85, "BEV 隐空间", col, col)
        box(11.28, y, 4.40, .85, out, col)
        arrow((2.84, y), (3.84, y), MUTED)
        arrow((6.86, y), (9.03, y), col)
        if i:
            ax.text(7.96, y+.18, "V4 解码", color=col, fontsize=11, ha="center")
        box(5.35, y+1.40, 4.45, .78, objective, col)
        arrow((5.35, y+.96), (5.35, y+.46), col)
        ax.text(5.55, y+.72, "梯度", color=col, va="center", fontsize=11)
        ax.text(7.95, y+1.40, note, color=DARK, va="center", fontsize=12)
    ax.set_ylim(-.96, 6.18)
    box(5.35, -.56, 5.5, .66, "后续接入   /   自监督视觉与视频几何场", TEAL, dashed=True)
    arrow((5.35, -.20), (5.35, .54), TEAL, dashed=True)
    ax.text(8.35, -.56, "虚线为计划中的无标注视频监督", va="center", color=MUTED, fontsize=12)
    save(fig, "latent_shaping")


def gap_breakdown(val):
    """Decompose the default selector's gap using each slice's own oracle."""
    fig, ax = plt.subplots(figsize=(13.2, 4.5))
    fig.subplots_adjust(left=.14, right=.975, bottom=.16, top=.81)
    ax.set(xlim=(.80, 1), ylim=(-.64, 1.66), yticks=[1, 0], yticklabels=["全量 val", "≥10 m/s"])
    ax.set_xticks(np.arange(.80, 1.001, .04))
    ax.set_xlabel("PDMS    /    横轴从 0.80 起")
    ax.tick_params(axis="y", pad=12, labelsize=14, colors=DARK)
    ax.grid(axis="x")
    for y, key in [(1, "all"), (0, "≥10")]:
        d = val[key]["v3"]
        current, gap = d["PDMS"], d["gap"]
        zero, other = gap["zero"], gap["nonzero"]
        fixed = gap["zero_only_ceiling"]
        total = val[key]["v3_candidates"]["oracle"]
        np.testing.assert_allclose([current+zero, fixed+other], [fixed, total])
        for start, end, col, label, value in [
            (0, current, TEAL, "默认选轨", f"{current:.4f}"),
            (current, fixed, RED, "零分帧贡献（百分点）", f"+{100*zero:.2f}"),
            (fixed, total, "#CFDFEF", "非零分帧贡献（百分点）", f"+{100*other:.2f}")]:
            ax.barh(y, end-start, .36, left=start, color=col, label=label if y else None)
            ax.text((max(.8, start)+end)/2, y, value, color=DARK if start == fixed else "white",
                    fontsize=13, va="center", ha="center", weight="bold")
        ax.text(.80, y+.34, f"相差 {100*(zero+other):.2f} 个百分点", va="center", fontsize=12, color=DARK)
        ax.text(.862, y+.34, f"零分帧占 {zero/(zero+other):.1%}", va="center", fontsize=13, color=RED)
        ax.text(total, y+.34, f"Oracle  {total:.4f}", ha="right", va="center", color=DARK, fontsize=12)
        ax.plot([fixed, fixed], [y-.18, y-.29], color=RED, lw=1.4)
        ax.text(fixed, y-.4, f"仅替换零分帧  {fixed:.4f}", va="center", ha="center", fontsize=11, color=RED)
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(.49, 1.07), columnspacing=2.5)
    save(fig, "gap_breakdown")


def attribution():
    study = read(FB / "summary.json")
    vmax = study["fixed_vmax"]
    token = next(i["token"] for i in study["rows"] if i["index"] == 3018)
    maps = []
    for name in ["bev_planner_ego_query", "bev_planner"]:
        p = Path("eval_results/bev_attribution") / name
        assert next(i["token"] for i in read(p / "summary.json")["records"] if i["index"] == 3018) == token
        maps.append((load(p / "maps_3018.npz")["raw_per_waypoint"].mean(1), load(p / "aggregate.npz")["extent"]))
    maps.append((load(FB / "3018.npz")["raw"], [-16, 48, -32, 32]))
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 7), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=.06, wspace=.07)
    for col, ((maps_xy, extent), title) in enumerate(zip(maps, ["BEV-Planner  /  Ego Query",
                                                                "BEV-Planner  /  无显式自车状态", "FB-MMP"])):
        for row, axis in enumerate("xy"):
            ax = axes[row, col]
            im = ax.imshow(maps_xy[row], cmap="magma", vmin=0, vmax=vmax, origin="lower", extent=extent,
                           interpolation="nearest")
            ax.plot(0, 0, marker="+", ms=8, color="#79F2FF")
            ax.set(xlim=(-16, 48), ylim=(-32, 32), xticks=[-10, 0, 20, 40], yticks=[-20, 0, 20])
            if row == 0:
                ax.set_title(title, fontsize=12)
            if col == 0:
                ax.set_ylabel(f"{axis} 归因   /   向左（m）")
            if row == 1:
                ax.set_xlabel("向前（m）")
    fig.colorbar(im, ax=axes, shrink=.82, pad=.025, label="Input × Grad", format="%.4f")
    save(fig, "attribution")


def scoring(val):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1.55, 1]})
    fig.subplots_adjust(wspace=.22, bottom=.2)
    keys = ["NC", "DAC", "TTC", "EP", "Comfort", "PDMS", "Oracle"]
    x = np.arange(len(keys))
    ax = axes[0]
    for dx, col, label, k in [(-.17, BLUE, "全部", "all"), (.17, TEAL, "≥10 m/s", "≥10")]:
        y = [val[k]["listwise"][i] for i in keys[:-1]] + [val[k]["depth_candidates"]["oracle"]]
        ax.bar(x+dx, y, width=.31, color=col, label=label)
        ax.bar(x[-1]+dx, y[-1], width=.31, color="white", edgecolor=col, hatch="///")
    ax.set(xticks=x, xticklabels=keys, ylim=(0, 1.05))
    ax.grid(axis="y")
    ax.set_title("Listwise v1 默认选轨  /  val", loc="left")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, -.33))
    ax = axes[1]
    x = np.arange(4)
    for label, a, b, col, offsets in [("Listwise v1", "list_oof", "listwise", BLUE, [-.14, .14, .14, -.14]),
                                      ("V3-A", "v3_oof", "v3", TEAL, [.16, -.14, -.11, .16])]:
        diff = np.array([100*(val[k][a]["PDMS"]-val[k][b]["PDMS"]) for k in SPEEDS])
        ax.plot(x, diff, color=col, marker="o", lw=2.5, label=label)
        for i, v in enumerate(diff):
            ax.text(i, v+offsets[i], f"{v:+.2f}", color=col, ha="center", va="center", fontsize=11)
    ax.set(xticks=x, xticklabels=SPEEDS, xlim=(-.33, 3.33))
    ax.set_ylim(-.5, 1.78)
    ax.axhline(0, c=MUTED, lw=1)
    ax.grid(axis="y")
    ax.set_title("五折 OOF 相对各自默认的增益（百分点）", loc="left")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, -.33))
    save(fig, "scorer")


def zero_rates(val):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.8, 4), gridspec_kw={"width_ratios": [1.08, 1]})
    fig.subplots_adjust(wspace=.33, bottom=.23)
    x = np.arange(4)
    for step, name, label, c in [(-.18, "depth", "Depth", BLUE), (.18, "v3", "V3-A", TEAL)]:
        y = [val[k][name + "_candidates"]["zero"] * 100 for k in SPEEDS]
        rects = a.bar(x+step, y, .34, color=c, label=label)
        a.bar_label(rects, fmt="%.1f", padding=3, fontsize=10)
    a.set(xticks=x, xticklabels=SPEEDS, ylim=(0, 33))
    a.set_title("每个速度段内的候选零分率（%）", loc="left")
    a.grid(axis="y")
    a.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, -.35))
    b.set_title("V3-A 零分候选的失分构成（%）", loc="left")
    b.set(yticks=[0, 1], yticklabels=["全部", "≥10 m/s"], xlim=(0, 100), ylim=(1.6, -.6))
    for i, key in enumerate(["all", "≥10"]):
        counts = np.array(val[key]["v3_candidates"]["events"])
        assert counts[-1] == 0
        left = 0
        for v, col, label in zip(counts / counts.sum() * 100, [RED, BLUE, GOLD], ["仅 DAC", "仅 NC", "两者同时"]):
            b.barh(i, v, .46, left=left, color=col, label=label if i == 0 else None)
            b.text(left+v/2, i if v > 10 else i-.36, f"{v:.1f}", ha="center", va="center",
                   color="white" if v > 10 else DARK)
            left += v
    b.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, -.35), columnspacing=1.0, fontsize=11)
    save(fig, "zero_rates")


def rings(raw):
    poly = json.loads(raw.item())
    coords = poly["coordinates"]
    for part in coords if poly["type"] == "MultiPolygon" else [coords]:
        for i, vertices in enumerate(part):
            yield i, np.array(vertices)[:, :2]


def case_data(data, token):
    d = {k[len(token)+1:]: v for k, v in data.items() if k.startswith(token)}
    d["speed"] = np.linalg.norm(data["velocity"][data["tokens"] == token])
    return d


def cases(data):
    fig, axes = plt.subplots(2, 4, figsize=(16.2, 6.6), gridspec_kw={"width_ratios": [1.68, 1.08, 1, 1.18]})
    fig.subplots_adjust(hspace=.53, wspace=.25, bottom=.17, left=.052, right=.99)
    for i, token in enumerate(CASES):
        d = case_data(data, token)
        t, xy = int(d["t"]), d["xy"]
        a, angle, b, c = axes[i]
        # Heading is sampled at 4 s. The chord covers 3.5–4 s, not the first violation.
        dx, dy = xy[0, -1] - xy[0, -6]
        movement, heading = np.arctan2(dy, dx), d["yaw"][0, -1]
        diff = abs(np.degrees(np.angle(np.exp(1j * (movement - heading)))))
        angle.set(xlim=(0, 10), ylim=(0, 7.4), xticks=[], yticks=[], facecolor="#FFF7F3")
        angle.set_aspect("equal")
        for spine in angle.spines.values():
            spine.set_visible(True)
            spine.set_color("#E8AB9D")
        angle.set_title(f"蟹行夹角   {diff:.1f}°", color=RED, loc="left")
        angle.text(.7, 6.37, f"末段位移方向  {np.degrees(movement):+.1f}°", color=BLUE, va="center")
        angle.text(.7, 5.08, f"末点车头朝向  {np.degrees(heading):+.1f}°", color=DARK, va="center")
        origin = (.91, 1.18)
        for v, color in [(movement, BLUE), (heading, DARK)]:
            angle.annotate("", xy=np.array(origin)+8.22*np.array([np.cos(v), np.sin(v)]), xytext=origin,
                           arrowprops=dict(arrowstyle="-|>", color=color, lw=2, mutation_scale=14, shrinkA=0))
        lo, hi = sorted(np.degrees([movement, heading]))
        angle.add_patch(Arc(origin, 10, 10, theta1=lo, theta2=hi, color=RED, lw=2.7))
        if i == 1:
            angle.set_xlabel("左偏为正，右偏为负")
        a.set_title(f"{'AB'[i]}   {d['speed']:.2f} m/s    /    第 {int(d['mode'])} 号候选", loc="left")
        b.set_title(f"首越界  {t/10:.1f} s", loc="left")
        c.set_title("车角最小余量（m）", loc="left")
        for ax in a, b:
            ax.set_facecolor("#D3DCE3")
            for hole, vs in rings(d["area"]):
                ax.add_patch(Polygon(vs, facecolor="#F8FAFA" if not hole else "#D3DCE3", edgecolor=GREY, lw=1.1))
            ax.set_aspect("equal", adjustable="box")
            for j, col in enumerate([BLUE, RED]):
                ax.plot(*xy[j].T, color=col, lw=2, ls="-" if j == 0 else "--")
                ax.add_patch(Polygon(d["corners"][j, t], lw=1.65, ec=col, fc=col+"1A"))
                ax.plot(*xy[j, t], "o", ms=4, color=col)
            bad = d["corners"][1, t, d["bad"][1, t]]
            ax.scatter(*bad.T, s=68, marker="X", edgecolor="white", linewidth=.7, color=RED, zorder=9)
            ax.tick_params(labelsize=10)
        a.plot(*xy[0, 5::5].T, "o", ms=4.5, color=BLUE)
        yaw = d["yaw"][0, 5::5]
        a.quiver(*xy[0, 5::5].T, np.cos(yaw), np.sin(yaw), angles="xy", units="xy",
                 scale_units="xy", scale=.36 if i == 0 else .68, width=.12 if i == 0 else .08, color=DARK)
        a.set(xlim=(-2, 53 if i == 0 else 27), ylim=(-9, 15.8) if i == 0 else (-4.5, 8.6), ylabel="向左（m）")
        center = d["corners"][:, t].mean((0, 1))
        b.set(xlim=(center[0]-5.9, center[0]+5.9), ylim=(center[1]-4.5, center[1]+4.5))
        for values, col in zip(d["margins"], [BLUE, RED]):
            c.plot(np.arange(41)/10, values, lw=2, color=col)
            c.scatter(t/10, values[t], color=col, s=36, zorder=4)
        c.axhline(0, lw=1.1, color=DARK)
        c.axvline(t/10, color=RED, lw=1, ls=":")
        c.set(xlim=(0, 4.05), xticks=range(5))
        c.set_ylim(bottom=-.55)
        c.grid(axis="y")
        if i == 1:
            for ax in a, b:
                ax.set_xlabel("向前（m）")
            c.set_xlabel("时间（s）")
    handles = [Line2D([], [], color=BLUE, lw=2, marker="o", label="开环航点与插值"),
               Line2D([], [], color=RED, ls="--", lw=2, label="LQR 跟踪"),
               Patch(facecolor="#D3DCE3", label="可行驶区外"),
               Line2D([], [], color=RED, ls="", marker="X", label="越界车角")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.01))
    save(fig, "tracking_cases")


def fields(data):
    d = case_data(data, CASES[0])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=.08, bottom=.24)
    cmap = LinearSegmentedColormap.from_list("road", ["#B84D37", "#F3B99D", "#FCF9ED", "#9DD9C9", "#188982"])
    for ax, grid, end, title in zip(axes, [d["old"], d["sdf"]], [52, 76],
                                    ["V3-A   /   DRIVABLE_AREA", "V4   /   三图层与半格修正"]):
        ax.set_facecolor("#E6EBEF")
        f = grid.astype(float)
        im = ax.imshow(f, vmin=-6, vmax=6, cmap=cmap, extent=(-20, end, -36, 36), origin="lower")
        for _, v in rings(d["road"]):
            ax.plot(*v.T, color=DARK, lw=.8)
        gy, gx = np.gradient(f, .25)
        y, x = np.mgrid[4:f.shape[0]:13, 4:f.shape[1]:13]
        sel = (np.abs(f[y, x]) < 2.6) & (np.hypot(gx[y, x], gy[y, x]) > .5)
        y, x = y[sel], x[sel]
        ax.quiver((x+.5)*.25-20, (y+.5)*.25-36, gx[y, x], gy[y, x], angles="xy", scale_units="xy",
                  scale=.48, width=.0028, color=DARK, pivot="mid")
        ax.plot(0, 0, marker=">", ms=9, color=BLUE, mec="white")
        ax.axvline(52, ls="--", lw=1.3, c=DARK)
        ax.set(xlim=(-20, 76), ylim=(-36, 36), xticks=[-20, 0, 20, 40, 52, 76], xlabel="向前（m）")
        ax.set_title(title, loc="left")
    axes[0].text(64, 0, "旧场外", ha="center", va="center", color=MUTED, bbox=dict(fc="#E6EBEF", ec="none"))
    axes[0].set_ylabel("向左（m）")
    colorbar = fig.add_axes([.295, .08, .44, .03])
    fig.colorbar(im, cax=colorbar, orientation="horizontal", extend="both", label="有符号距离（m）   路内为正")
    save(fig, "road_sdf")


def cdf(groups):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    fig.subplots_adjust(wspace=.18, bottom=.25)
    for j, ax in enumerate(axes):
        ax.set(xlim=(0, [12, 7][j]), ylim=(0, 103), yticks=[0, 25, 50, 75, 90, 100])
        ax.set_title(["逐状态位置误差（m）", "逐轨最大横向偏差（m）"][j], loc="left")
        ax.grid()
        for (key, x), label, col in zip(groups.items(), ["旧静态锚点", "V3-A 已训练候选", "V4 初始控制锚点"], COLORS):
            a = np.sort((x[..., 0] if j == 0 else x[..., 1].max(-1)).ravel())
            ax.plot(a, np.arange(1, len(a)+1)*100/len(a), color=col, lw=2.2, label=label)
            val = np.median(a)
            ax.scatter(val, 50, color=col, s=48, zorder=4)
            if j == 0:
                if key == "control":
                    tail = np.quantile(a, [.90, .95, .99])
                    ax.text(.62, .14, "V4 控制锚点\n" + "\n".join(
                        f"p{p}   {v:.4f} m" for p, v in zip((90, 95, 99), tail)),
                        transform=ax.transAxes, color=col, linespacing=1.45,
                        bbox=dict(fc="#F1F8F7", ec="none", pad=8))
                ax.annotate(f"{val:.4f}", (val, 50), xytext=(5, [-26, 10, 25][["static", "v3", "control"].index(key)]),
                            textcoords="offset points", color=col, fontsize=11, bbox=dict(fc="white", ec="none", pad=1, alpha=.9),
                            arrowprops=dict(arrowstyle="-", color=col))
    axes[0].set_ylabel("累计占比（%）")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(.5, .005))
    save(fig, "tracking_cdf")


def main():
    style()
    FIG.mkdir(parents=True, exist_ok=True)
    data = load(OUT / "val.npz")
    test, val = navtest(), validation(data)
    stats, groups = tracking(data, load(A / "anchor_val.npz"))
    recap = dict(navtest=test, val=val, tracking=stats, quantiles=[50, 90, 95, 99],
                 event_order=["DAC only", "NC only", "both", "other"],
                 inputs={str(p): sha(p) for p in [OUT / "val.npz", A / "anchor_val.npz",
                         V2 / "final_ema_pdms_raw/all64_pdm_table.npz", V3 / "paired.npz"]})
    (OUT / "summary.json").write_text(json.dumps(recap, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    overview(test)
    latent_shaping()
    gap_breakdown(val)
    attribution()
    scoring(val)
    zero_rates(val)
    cases(data)
    fields(data)
    cdf(groups)


if __name__ == "__main__":
    main()
