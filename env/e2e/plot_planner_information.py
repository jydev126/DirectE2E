"""Rebuild the seven reader-facing figures, without inference or fitting.

From the repository root run python -m env.e2e.plot_planner_information.
Uses the paired inputs of plot_physical_brief, the original nuScenes interventions,
the per-frame listwise audit and its validation Oracle. Figures share a fixed
colour scheme. All geometry, heat maps and labels are drawn from numeric data.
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
from matplotlib.patches import Arc, Patch, Polygon, Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np

from env.e2e.plot_physical_brief import (A, CASES, E, FB, FIG, OUT, SPEEDS, V2,
    case_data, load, navtest, read, rings, sha, tracking, validation)

INK, SLATE, GRID = "#12364A", "#496276", "#DCE7EC"
BLUE, TEAL, RED, AMBER = "#2760AE", "#00796D", "#C64235", "#EAA245"
GREY, ICE, MINT, ROSE = "#647C91", "#F0F5FA", "#EBF7F4", "#FFF0EC"
LIST = E / "navsim_depth_listwise_scorer"
OLD = Path("eval_results/bev_attribution")
BLIND = Path("eval_results/blind_test_audited")
OLD_NAMES = ["bev_planner_ego_query", "bev_planner"]
VISUAL = ["带自车状态的旧基线", "去显式状态的旧基线", "纯视觉模仿基线"]
TRACK = ["旧静态坐标锚点（未训练）", "连续物理势场方案（已训练）", "最新控制锚点（未训练）"]
COLORS = [GREY, BLUE, TEAL]
FILES = []


def static_font(family):
    """Some Matplotlib builds read only weight 100 from the system variable TTC."""
    font = next(t for t in font_manager.fontManager.ttflist if t.name == family)
    if not font.fname.endswith("-VF.ttc") or font.weight != 100:
        return
    from fontTools import subset
    from fontTools.ttLib import TTCollection, TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    chars = "".join(sorted(set(Path(__file__).read_text()) | set("−×≥℃")))
    key = hashlib.sha256((font.fname + chars).encode()).hexdigest()[:12]
    cache = Path("temp/brief_mpl_cache")
    cache.mkdir(parents=True, exist_ok=True)
    for weight in (400, 700):
        path = cache / f"sc-{key}-{weight}.ttf"
        if not path.exists():
            with TTCollection(font.fname, lazy=True) as coll:
                index = next(i for i, face in enumerate(coll.fonts)
                             if face["name"].getDebugName(1) == family)
            face = TTFont(font.fname, fontNumber=index)
            for table in ("VORG", "VVAR", "vhea", "vmtx"):
                if table in face:
                    del face[table]  # no vertical text in the plots
            sub = subset.Subsetter()
            sub.populate(text=chars)
            sub.subset(face)
            instantiateVariableFont(face, {"wght": weight}, inplace=True)
            face.save(path)
        font_manager.fontManager.addfont(str(path))


def style():
    cjk = next(s for s in ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei",
                           "Droid Sans Fallback", "Noto Sans CJK JP", "SimHei")
               if s in font_manager.get_font_names())
    static_font(cjk)
    plt.rcParams.update({"font.family": ["DejaVu Sans", cjk], "font.size": 13,
        "text.color": INK, "axes.labelcolor": SLATE, "axes.titlecolor": INK,
        "axes.titlepad": 12, "axes.titlesize": 15, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": GRID, "axes.axisbelow": True,
        "xtick.color": SLATE, "ytick.color": SLATE, "xtick.major.size": 0,
        "ytick.major.size": 0, "xtick.labelsize": 12, "ytick.labelsize": 12,
        "grid.color": GRID, "legend.frameon": False, "legend.fontsize": 12.5,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 220})


def save(fig, name):
    path = FIG / (name + ".png")
    fig.savefig(path, facecolor="white", metadata={"Title": name})
    plt.close(fig)
    FILES.append(path)


def txt(f, x, y, s, col=INK, size=14, bold=False, ha="left", **kwargs):
    return f.text(x, y, s, color=col, fontsize=size, va="center", ha=ha,
                  fontweight="bold" if bold else "normal", **kwargs)


def band(f, xywh, col):
    f.add_artist(Rectangle(xywh[:2], *xywh[2:], fc=col, ec="none",
                           transform=f.transFigure, zorder=-5))


def plain(a):
    for s in a.spines.values():
        s.set_visible(False)
    a.set_xticks([])
    a.set_yticks([])


def overview(test):
    f = plt.figure(figsize=(13.6, 6.45))
    stages = [("堵死捷径、验真视觉", "换图后，预测变多少？"),
              ("拆解打分、防刷分失真", "风险能改变选择吗？"),
              ("去感知头、立物理势场", "车身离边界还有多远？"),
              ("换控制空间、治闭环蟹行", "控制器能跟上吗？")]
    for j, ((head, q), color) in enumerate(zip(stages, (SLATE, BLUE, TEAL, INK))):
        x = .012 + j * .247
        band(f, (x, .758, .234, .216), (ICE, ICE, MINT, MINT)[j])
        band(f, (x, .967, .234, .008), color)
        txt(f, x+.014, .93, f"0{j+1}", color, 13, True)
        if j < 3:
            txt(f, x+.218, .929, "→", color, 18, True, "right")
        txt(f, x+.014, .875, head, color, 14, True)
        txt(f, x+.014, .803, q, SLATE, 12.7)
    txt(f, .019, .687, "独立测试集  ·  12,146 帧", INK, 16, True)
    handles = [Line2D([], [], marker=m, mfc=fc, mec=INK, mew=1.6, ms=8, ls="", label=s)
               for m, fc, s in [("o", INK, "实测选轨 PDMS"), ("D", "white", "同组 64 选 1 理论上限（Oracle）")]]
    f.legend(handles=handles, loc="center right", ncol=2, bbox_to_anchor=(.994, .687),
             columnspacing=1.5, handletextpad=.35, fontsize=13)
    methods = [("重感知基线", "expected", "v2a", GREY),
               ("无感知头基础版", "depth", "depth", "#5686BD"),
               ("独立列表打分器", "listwise_v1", "depth", BLUE),
               ("连续物理势场（默认）", "default", "v3", TEAL),
               ("连续物理势场（适配）", "adapted", "v3", TEAL)]
    txt(f, .019, .591, "方案", SLATE, 13, True)
    axes = []
    for x, w, title in [(.246, .299, "综合分 PDMS"), (.586, .184, "选轨 ADE（m）"),
                        (.799, .186, "候选零分率")]:
        ax = f.add_axes([x, .102, w, .45])
        axes.append(ax)
        txt(f, x, .591, title, SLATE, 13.3, True)
        ax.set_ylim(4.5, -.5)
        ax.set_yticks([])
        ax.set_frame_on(False)
        ax.patch.set_alpha(0)
    axes[0].set(xlim=(.86, 1), xticks=[.86, .90, .94, .98])
    axes[1].set(xlim=(0, 3.0), xticks=[0, 1, 2])
    axes[2].set(xlim=(0, 24), xticks=[0, 10, 20])
    axes[2].xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    for ax in axes:
        ax.grid(axis="x", lw=.8)
    for row, (label, key, gen, col) in enumerate(methods):
        y = .507 - .09*row
        if row == 3:
            band(f, (.012, y-.043, .976, .086), MINT)
        txt(f, .019, y, label, col, 13.4, row == 3)
        scores = test["all"][key]
        candidates = test["candidate_rates"][gen]
        x, high = scores["PDMS"], candidates["oracle"]
        ax = axes[0]
        ax.plot([x, high], [row, row], c=col, alpha=.42, lw=1.8)
        ax.scatter(x, row, s=82, color=col, zorder=5)
        ax.scatter(high, row, marker="D", s=64, lw=2, ec=col, fc="white", zorder=5)
        for p, offset, ha in [(x, .005, "left"), (high, -.005, "right")]:
            ax.text(p+offset, row-.013, f"{p:.3f}", color=col, ha=ha, va="center",
                    fontsize=13.2, weight="bold" if p == x else "normal",
                    bbox=dict(pad=.3, fc=MINT if row == 3 else "white", ec="none"))
        for ax, value, title, pad in [(axes[1], scores["ADE"], f"{scores['ADE']:.2f}", .085),
                                      (axes[2], 100*candidates["zero"], f"{candidates['zero']:.2%}", .57)]:
            ax.barh(row, value, height=.38, color=col)
            ax.text(value+pad, row, title, color=col, fontsize=13, va="center", weight="bold")
    save(f, "fig1_overview")


def attribution():
    study = read(FB / "summary.json")
    token = next(r["token"] for r in study["rows"] if r["index"] == 3018)
    maps = []
    for name in OLD_NAMES:
        p = OLD / name
        row = next(r for r in read(p / "summary.json")["records"] if r["index"] == 3018)
        assert row["token"] == token and row["stratum"] == "right"
        maps.append((load(p / "maps_3018.npz")["raw_per_waypoint"].mean(1), load(p / "aggregate.npz")["extent"]))
    maps.append((load(FB / "3018.npz")["raw"], [-16, 48, -32, 32]))
    f = plt.figure(figsize=(12.8, 8.3))
    vmax = study["fixed_vmax"]
    cmap = LinearSegmentedColormap.from_list("activation", ["#0B2035", "#294E75", "#9F4460",
                                                           "#DF5F39", "#FFAC43", "#FFF7B3"])
    for j, ((heat, extent), title) in enumerate(zip(maps, [*VISUAL[:2], "堵死泄露的纯视觉模仿基线"])):
        x = .08 + .3*j
        txt(f, x+.122, .946, title, INK, 14.4, True, "center")
        for row in range(2):
            ax = f.add_axes([x, [.536, .125][row], .244, .376])
            im = ax.imshow(heat[row], cmap=cmap, origin="lower", extent=extent,
                           interpolation="nearest", vmin=0, vmax=vmax)
            ax.set(xlim=(-16, 48), ylim=(-32, 32), xticks=[-10, 0, 20, 40], yticks=[-20, 0, 20])
            if j == 0:
                ax.set_ylabel(("轨迹 x 归因" if not row else "轨迹 y 归因")+"  ·  向左（m）", color=INK)
            if row == 0:
                ax.tick_params(labelbottom=False)
            for c, w in [(INK, 4.1), ("#48F7FB", 2.3)]:
                ax.plot(0, 0, marker="+", ms=12, mew=w, color=c)
    txt(f, .08, .04, "向前（m）", SLATE, 12.3)
    txt(f, .334, .04, "输入 × 梯度的归因强度", SLATE, 12.2, ha="right")
    bar = f.add_axes([.364, .032, .31, .02])
    cb = f.colorbar(im, cax=bar, orientation="horizontal", extend="max", ticks=[0, vmax])
    cb.ax.set_xticklabels(["0", f"{vmax:.5f}"])
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.tick_params(labelsize=10.5, pad=1)
    txt(f, .718, .041, "＋", "#008593", 19, True)
    txt(f, .75, .04, "自车位置", INK, 12)
    save(f, "fig2_attribution")


def scorer(val, oracle):
    f = plt.figure(figsize=(13.8, 5.9))
    txt(f, .019, .93, "同一组候选，分差出在哪一项？", INK, 16.4, True)
    txt(f, .526, .93, "五折调权后，综合分提高了多少？", INK, 16.4, True)
    txt(f, .019, .852, "验证集  ·  18,179 帧", SLATE, 12.5)
    txt(f, .526, .852, "相对各自默认选轨的 PDMS 变化（百分点）", SLATE, 12.5)
    band(f, (.497, .155, .001, .655), GRID)
    stats = val["all"]["listwise"]
    metrics = [("NC", "避碰"), ("DAC", "道路合规"), ("TTC", "碰撞预警"),
               ("EP", "行驶进度"), ("Comfort", "舒适度")]
    ax = f.add_axes([.142, .234, .205, .467])
    plain(ax)
    ax.patch.set_alpha(0)
    ax.set(xlim=(.84, 1.009), ylim=(4.5, -.5), xticks=[.85, .90, .95, 1.])
    ax.grid(axis="x")
    txt(f, .019, .755, "分项", SLATE, 12.2)
    txt(f, .135, .755, "●", BLUE, 12)
    txt(f, .155, .755, "独立列表打分器", BLUE, 12.3)
    txt(f, .309, .755, "◇", TEAL, 16, True)
    txt(f, .332, .755, "同组理论上限", TEAL, 12.3)
    for j, (k, name) in enumerate(metrics):
        y = .701 - (j+.5)*.467/5
        if j in [2, 3]:
            band(f, (.013, y-.043, .47, .086), ICE)
        suffix = "  "+k if k != "Comfort" else ""
        txt(f, .019, y, name+suffix, INK, 12.3)
        a, b = stats[k], oracle[k]
        ax.plot([a,b], [j,j], lw=2.5, c="#AEC4D3")
        ax.scatter(b, j, s=102, marker="D", edgecolor=TEAL, facecolor="white", lw=2.1, zorder=3)
        ax.scatter(a, j, s=51, c=BLUE, zorder=4)
        txt(f, .379, y, f"{a:.4f}", BLUE, 12.1, True, "center")
        txt(f, .449, y, f"{b:.4f}", TEAL, 12.1, True, "center")
    ax = f.add_axes([.565, .234, .42, .489])
    x = np.arange(4)
    ax.axvspan(2.54, 3.48, fc=ROSE)
    ax.axhline(0, color=SLATE, lw=1.05)
    ax.set(xlim=(-.49, 3.49), xticks=x, xticklabels=SPEEDS, ylim=(-.52, 1.82), yticks=[0,.5,1,1.5])
    ax.grid(axis="y")
    for shift, col, name, orig, oof in [(-.19, BLUE, "独立列表打分器", "listwise", "list_oof"),
                                       (.19, TEAL, "连续物理势场方案", "v3", "v3_oof")]:
        diff = [100*(val[k][oof]["PDMS"]-val[k][orig]["PDMS"]) for k in SPEEDS]
        ax.bar(x+shift, diff, width=.29, color=col, label=name)
        for j, v in enumerate(diff):
            ax.text(j+shift, v+np.sign(v)*.133, f"{v:+.2f}".replace("-", "−"), ha="center",
                    va="center", color=RED if j == 3 and v < 0 else col, fontsize=11.3, weight="bold")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, .992),
              handlelength=1.2, handletextpad=.45, columnspacing=1.5)
    txt(f, .776, .131, "当前车速（m/s）", SLATE, 12.1, ha="center")
    txt(f, .019, .065, f"实测 PDMS  {stats['PDMS']:.4f}     同组上限  {oracle['PDMS']:.4f}", INK, 13.3, True)
    txt(f, .526, .065, "≥10 m/s 时，独立列表打分器调权后失分", RED, 13.3, True)
    save(f, "fig3_scorer")


def zero_and_gap(val):
    f = plt.figure(figsize=(13.5, 8.55))
    txt(f, .022, .953, "A   车速越高，候选零分率越高", INK, 16, True)
    txt(f, .516, .953, "B   零分候选中，有多少涉及道路出界？", INK, 16, True)
    band(f, (.483, .554, .0012, .35), GRID)
    a = f.add_axes([.074, .617, .38, .267])
    x = np.arange(4)
    rates = [100*val[k]["v3_candidates"]["zero"] for k in SPEEDS]
    a.set(ylim=(0, 35), yticks=[0,10,20,30], xticks=x, xticklabels=SPEEDS)
    a.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    a.grid(axis="y")
    for i, pct in enumerate(rates):
        c = TEAL if i != 3 else RED
        a.bar(i, pct, width=.62, color=c)
        a.text(i, pct+1.05, f"{pct:.1f}%", color=c, fontsize=14,
               fontweight="bold", va="bottom", ha="center")
    txt(f, .262, .555, "当前车速（m/s）", SLATE, 12, ha="center")
    counts = np.array(val["all"]["v3_candidates"]["events"])
    assert counts[3] == 0
    frac = counts/counts.sum()
    txt(f, .516, .864, f"{frac[0]+frac[2]:.1%}", RED, 26, True)
    txt(f, .655, .862, f"道路出界  {counts[0]+counts[2]:,} / {counts.sum():,} 条", RED, 13.2, True)
    left = .516
    for j, (name, col) in enumerate([("仅道路出界", RED), ("仅避碰项归零", BLUE), ("道路与避碰同时归零", AMBER)]):
        w = .455*frac[j]
        band(f, (left, .775, w-.0014, .04), col)
        left += w
        y = .720 - .069*j
        band(f, (.518, y-.009, .0115, .018), col)
        txt(f, .543, y, name, INK, 13)
        txt(f, .845, y, f"{counts[j]:,} 条", SLATE, 13, ha="right")
        txt(f, .969, y, f"{frac[j]:.1%}", INK, 13, True, "right")
    band(f, (.018, .511, .961, .002), GRID)
    txt(f, .022, .46, "C   实际选轨与同组理论上限之间的差距", INK, 16, True)
    h = [Patch(fc=c, label=name) for c, name in [(TEAL,"已得分"),(RED,"零分帧损失"),("#C5D9EC","非零分帧损失")]]
    f.legend(handles=h, loc="center right", bbox_to_anchor=(.989, .46), ncol=3,
             columnspacing=1.15, handlelength=1.15, handletextpad=.43)
    ax = f.add_axes([.159, .107, .808, .299])
    ax.set(xlim=(.80,1.), ylim=(-.44,1.64), yticks=[1,0], yticklabels=["全量", "≥10 m/s"],
           xticks=[.80,.84,.88,.92,.96,1.])
    ax.tick_params(axis="y", labelsize=14, pad=10, colors=INK)
    ax.grid(axis="x")
    for y, key in [(1, "all"), (0, "≥10")]:
        d = val[key]["v3"]
        current, gap = d["PDMS"], d["gap"]
        zero, other = gap["zero"], gap["nonzero"]
        end = val[key]["v3_candidates"]["oracle"]
        cut = current+zero
        np.testing.assert_allclose(cut + other, end)
        for x0, x1, c, s in [(0, current, TEAL, f"{current:.4f}"),
                             (current, cut, RED, f"+{100*zero:.2f}"),
                             (cut, end, "#C5D9EC", f"+{100*other:.2f}")]:
            ax.barh(y, x1-x0, .388, left=x0, color=c)
            ax.text((max(.8,x0)+x1)/2, y, s, color=INK if x0==cut else "white",
                    ha="center", va="center", fontsize=14.1, weight="bold")
        ax.text(.8, y+.382, f"分差  {100*(zero+other):.2f} 个百分点", color=INK, va="center", fontsize=12.8)
        ax.text(.875, y+.382, f"零分帧占分差的 {zero/(zero+other):.1%}", color=RED,
                va="center", weight="bold", fontsize=13.1)
        ax.text(.997, y+.382, f"上限  {end:.4f}", color=INK, ha="right", va="center", fontsize=13.1)
    txt(f, .562, .028, "PDMS 从 0.80 起显示，条内增量以百分点计", SLATE, 12, ha="center")
    save(f, "fig4_zero_and_gap")


def frame_metrics(d):
    xy, t = d["xy"], int(d["t"])
    assert not d["bad"][0].any() and np.flatnonzero(d["bad"][1].any(1))[0] == t
    dx, dy = xy[0, -1] - xy[0, -6]
    yaw = d["yaw"][0]
    lateral = (xy[1,t] - xy[0,t]) @ np.array([-np.sin(yaw[t]), np.cos(yaw[t])])
    return dict(speed=float(d["speed"]), time=t/10, lateral=float(lateral),
                direction=float(np.degrees(np.arctan2(dy, dx))),
                heading=float(np.degrees(yaw[-1])), open_clearance=float(d["margins"][0,t]),
                tracked_clearance=float(d["margins"][1,t]),
                violations=(np.flatnonzero(d["bad"][1].any(1))/10).tolist())


def map_paths(ax, d, zoom):
    xy, t = d["xy"], int(d["t"])
    ax.set_facecolor("#D3DFE8")
    for hole, v in rings(d["area"]):
        ax.add_patch(Polygon(v, facecolor="#D3DFE8" if hole else "#F9FBFC", edgecolor=GREY, lw=1.15))
    ax.set_aspect("equal", adjustable="box")
    for j, col in enumerate([BLUE, RED]):
        ax.plot(*xy[j].T, color=col, lw=2.5, ls="-" if j == 0 else (0,(3,1.5)), zorder=3)
        ax.add_patch(Polygon(d["corners"][j,t], lw=1.85 if zoom else 1.28, ec=col, fc=col+"18", zorder=4))
        ax.plot(*xy[j,t], "o", ms=5.4, color=col, zorder=5)
    bad = d["corners"][1,t,d["bad"][1,t]]
    ax.scatter(*bad.T, s=145 if zoom else 72, marker="X", edgecolor="white", lw=.85, color=RED, zorder=8)
    if not zoom:
        ax.plot(*xy[0, 5::5].T, "o", ms=5.8, color=BLUE, zorder=4)
    ax.tick_params(labelsize=10.8)
    for s in ax.spines.values():
        s.set_visible(False)


def cases(data):
    f = plt.figure(figsize=(14.0, 8.65))
    handles = [Line2D([], [], color=BLUE, lw=2.6, marker="o", label="开环预测航点（在路内）"),
               Line2D([], [], color=RED, lw=2.5, ls="--", label="闭环实际跟踪轨迹（甩出界）"),
               Patch(facecolor="#D3DFE8", label="可行驶区外"),
               Line2D([], [], color=RED, marker="X", ms=10, ls="", label="首次越界车角")]
    f.legend(handles=handles, loc="center", ncol=4, bbox_to_anchor=(.5, .95), columnspacing=1.45,
             handlelength=1.9, handletextpad=.48, fontsize=13.1)
    details = {}
    for i, token in enumerate(CASES):
        d = case_data(data, token)
        m = details[token] = frame_metrics(d)
        t = int(d["t"])
        assert d["bad"][1, t, 3 if i == 0 else 0]
        if i == 1:
            assert d["bad"][1, t:].any(1).all()
        base = .572 - .409*i
        xmid, ymid = d["corners"][:, t].mean((0, 1))
        title = ["高速弯道", "近直行"][i]
        corner = ["右前角越界", "左前角越界至 4.0 s"][i]
        band(f, (.011, base+.247, .976, .075), ICE)
        txt(f, .027, base+.285, f"例 {'AB'[i]}    {m['speed']:.1f} m/s   {title}", INK, 16, True)
        loc = "右" if m["lateral"] < 0 else "左"
        txt(f, .374, base+.285,
            f"{m['time']:.1f} s  首次越界     后轴向{loc}偏出 {abs(m['lateral']):.2f} m     {corner}",
            RED, 14.5, True)
        # Preserve metres on both axes even in the zoom. Relative heading is to the initial ego frame.
        large = f.add_axes([.041, base-.042, .381, .26])
        small = f.add_axes([.46, base-.042, .225, .26])
        map_paths(large, d, False)
        map_paths(small, d, True)
        large.set(xlim=(-2,53) if not i else (-1,27), ylim=(-9,14) if not i else (-4.5,7.2),
                  xticks=[0,10,20,30,40,50] if not i else [0,5,10,15,20,25])
        small.set(xlim=(xmid-5.25,xmid+5.25), ylim=(ymid-3.75,ymid+3.75))
        angle = f.add_axes([.718, base-.042, .269, .26])
        plain(angle)
        angle.set_facecolor("#F3F8F9")
        angle.set(xlim=(0,10), ylim=(0,6))
        angle.set_aspect("equal", adjustable="box")
        direction, head = m["direction"], m["heading"]
        coords = np.array([.7, .44 if i else .93])
        texts = ["末段位移", "末点车头"]
        for j, (v, c) in enumerate([(direction, BLUE), (head, INK)]):
            word = "左" if v > 0 else "右"
            angle.text(.6, 5.2-j*.93, f"{texts[j]}向{word}  {abs(v):.1f}°", va="center",
                       fontsize=13.7, color=c, weight="bold")
            rad = np.deg2rad(v)
            angle.annotate("", xy=coords+np.array([np.cos(rad),np.sin(rad)])*8.65, xytext=coords,
                           arrowprops=dict(arrowstyle="-|>", lw=2.3, color=c, mutation_scale=15,
                                           shrinkA=0, shrinkB=0))
        angle.add_patch(Arc(coords, 10.8, 10.8, theta1=min(direction,head), theta2=max(direction,head),
                            color=RED, lw=2.8))
        angle.text(9.5, 5.21, f"相差 {abs(direction-head):.1f}°", ha="right", va="center",
                   fontsize=12.8, color=RED, weight="bold")
    for x, label in [( .232, "全程轨迹（向前 / 向左，m）"), (.57, "首次越界时的车身（m）"), (.854,"末段方向与车头朝向")]:
        txt(f, x, .041, label, SLATE, 12.6, ha="center")
    save(f, "fig5_tracking_cases")
    return details


def fields(data):
    d = case_data(data, CASES[0])
    f = plt.figure(figsize=(13.5, 5.9))
    cmap = LinearSegmentedColormap.from_list("distance",
            ["#CA6355", "#F5C3A8", "#FFFDF3", "#A5DFCE", TEAL])
    txt(f, .06, .937, "旧道路场   ·   前方 52 m", INK, 16, True)
    txt(f, .548, .937, "三图层道路场   ·   前方 76 m", INK, 16, True)
    txt(f, .06, .859, "单一可行驶区图层", SLATE, 13)
    txt(f, .548, .859, "道路区块、路口、停车区，修正半格偏移", SLATE, 13)
    for j, (key, end) in enumerate([("old",52), ("sdf",76)]):
        ax = f.add_axes([.057+.487*j, .295, .44, .514])
        grid = d[key].astype(float)
        assert grid.shape == (288, (end+20)*4)
        ax.set_facecolor("#E4EBF1")
        im = ax.imshow(grid, vmin=-6, vmax=6, cmap=cmap, extent=(-20,end,-36,36),
                       origin="lower", interpolation="nearest")
        for _, v in rings(d["road"]):
            ax.plot(*v.T, color=INK, lw=1.7)
        # Draw the true distance gradient. Pick boundary neighbourhoods at both sides.
        gy, gx = np.gradient(grid, .25)
        # Sample the raster zero-crossings once per boundary to avoid overlapping arrows.
        yy, xx = np.nonzero(np.diff(grid > 0, axis=0))
        near = (xx % 16 == 5) & (np.hypot(gx[yy,xx],gy[yy,xx])>.5)
        yy, xx = yy[near], xx[near]
        ax.quiver((xx+.5)*.25-20, (yy+.5)*.25-36, gx[yy,xx], gy[yy,xx], angles="xy",
                  scale_units="xy", scale=.27, width=.0036, color=INK, pivot="mid", zorder=3)
        ax.scatter(0, 0, marker=">", s=115, c=BLUE, ec="white", lw=1.4, zorder=4)
        ax.axvline(52, ls=(0,(4,3)), lw=1.75, c=INK)
        ax.set(xlim=(-12,76), ylim=(-17.5,26.5), xticks=[0,20,40,52,76], yticks=[-10,0,10,20])
        ax.set_xlabel("向前（m）")
        if not j:
            ax.set_ylabel("向左（m）")
        ax.text(51 if not j else 50.7, 21, "52 m 截断" if not j else "原截断线", ha="right", va="center",
                fontsize=12.3, color="white", weight="bold")
        if j:
            ax.annotate("", xy=(75.8,-9), xytext=(52.1,-9), arrowprops=dict(arrowstyle="<->",color="white", lw=2))
            ax.text(64,-13, "新增 24 m", ha="center", va="center", color="white", fontsize=12.4, weight="bold")
        else:
            ax.text(64, -11.5, "旧场未覆盖", color=SLATE, ha="center", va="center", weight="bold")
    bar = f.add_axes([.065, .12, .341, .032])
    f.colorbar(im, cax=bar, orientation="horizontal", extend="both", ticks=range(-6,7,3))
    txt(f, .235, .028, "距边界的有符号距离（m），路内为正", SLATE, 12.1, ha="center")
    handles = [Line2D([], [], c=INK, lw=2, label="三图层矢量边界"),
               Line2D([], [], c=BLUE, marker=">", ms=9, ls="", label="自车位置")]
    f.legend(handles=handles, loc="center", ncol=2, bbox_to_anchor=(.737, .14), columnspacing=1.15)
    txt(f, .737, .052, "深色箭头指向净距增大的方向", SLATE, 12.5, ha="center")
    save(f, "fig6_road_sdf")


def cdf(groups, stats):
    f = plt.figure(figsize=(13.6, 6.4))
    band(f, (.014, .841, .972, .142), MINT)
    static, v3, ctrl = [stats[k]["position"][0] for k in ("static","v3","control")]
    txt(f, .036, .913, f"{ctrl:.2f} m", TEAL, 24, True)
    txt(f, .202, .936, "未训练新锚点的位置误差中位数", INK, 14.8, True)
    txt(f, .202, .879, f"约为旧静态锚点的 1/{static/ctrl:.0f}、已训练上一代的 1/{v3/ctrl:.0f}", INK, 13.5)
    txt(f, .954, .913, "曲线越靠左，跟踪越准", TEAL, 15, True, ha="right")
    for j, (title, limit) in enumerate([("逐状态位置误差", 12), ("逐轨最大横向误差", 7)]):
        ax = f.add_axes([.079+.482*j, .236, .412, .476])
        ax.set(xlim=(0,limit), ylim=(0,103), yticks=[0,25,50,75,100])
        ax.set_title(title+"（m）", loc="left", fontsize=15)
        ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        ax.grid()
        ax.axhline(50, c=SLATE, lw=1.3, ls=(0,(3,3)))
        for i, (key, label, col) in enumerate(zip(["static", "v3", "control"], TRACK, COLORS)):
            x = groups[key]
            v = np.sort((x[...,0] if not j else x[...,1].max(-1)).ravel())
            xmid = np.median(v)
            # Render the empirical distribution (including the exact median and the tail).
            p = 100*np.arange(1,len(v)+1)/len(v)
            ax.plot(v, p, c=col, lw=2.65, label=label)
            ax.scatter(xmid, 50, c=col, s=70, edgecolor="white", lw=1, zorder=5)
            pos = [(.62,.397),(.62,.281),(.62,.165)][i]
            ax.text(*pos, f"{xmid:.2f} m", transform=ax.transAxes, color=col, ha="left",
                    va="center", fontsize=13.5, weight="bold")
            ax.plot([.565,.595],[pos[1]]*2, lw=3.4, c=col, transform=ax.transAxes)
        ax.text(.565,.514,"中位数", fontsize=12.7, va="bottom", transform=ax.transAxes, color=SLATE)
    f.legend(*f.axes[0].get_legend_handles_labels(), loc="center", ncol=3, bbox_to_anchor=(.5,.078),
             fontsize=12.7, handlelength=2.2, columnspacing=1.7, handletextpad=.48)
    save(f, "fig7_tracking_cdf")


def cross_checks():
    # The historic summary omits nuScenes and per-metric Oracle. Use the original audits.
    visual = {}
    historical = {}
    base = read(Path("work_dirs/phase0/baselines.json"))
    for name, folder in zip(VISUAL[:2], OLD_NAMES):
        b = read(BLIND / folder / "summary.json")
        meta = read(OLD / folder / "summary.json")
        digest = base[folder+".py"]["checkpoints"]["iter_10548_ema.pth"]["sha256"]
        assert meta["source_sha256"][meta["checkpoint"]] == digest
        historical[name] = dict(checkpoint_sha256=digest, config_sha256=meta["config_sha256"],
                                attribution_sha256=meta["source_sha256"])
        assert b["frames"] == 6019 and b["valid_frames"] == 5119
        visual[name] = [b["conditions"][k]["metrics"]["L2"] for k in ("baseline", "image_shuffle", "image_zero")]
    b = read(FB.parent/"scores/summary.json")
    assert b["all_frames"] == 6019 and b["full_future_frames"] == 5119
    visual[VISUAL[2]] = [b["conditions"][k]["L2"] for k in ("normal","image_shuffle","image_zero")]
    rows = read(FB / "summary.json")["rows"]
    assert len(rows) == 24
    deleted = {k: np.mean([[r["axes"][j][k] for j in range(2)] for r in rows], 0).tolist()
               for k in ("top5_delta", "random5_delta")}
    # Check the scale of the original imitation and safety contributions within top ten.
    with np.load(V2/"final_ema_pdms_raw/all64_pdm_table.npz") as a:
        im = a["z_im"].astype(float)
        nc,dac,ttc,_,_ = np.moveaxis(1/(1+np.exp(-a["z_safe"].astype(float))),-1,0)
        idx = np.argsort(-im,axis=1)[:,:10]
        sigma = {k:float(np.take_along_axis(x,idx,axis=1).std(1).mean())
                 for k,x in zip(("im","nc","dac","ttc"),(im,np.log(nc),np.log(dac),.5*np.log(ttc)))}
        share = float(np.mean(im.argmax(1)==a["selected"]))
    with (LIST/"val_diagnostics/degradation_frames.csv").open() as fp:
        ttc = [r for r in csv.DictReader(fp) if r["head"]=="TTC"]
    warned = [r for r in ttc if float(r["chosen_q_TTC"]) < float(r["native_q_TTC"])]
    necessary = sum(r["EP_pairwise_necessary"]=="True" for r in warned)
    assert (len(ttc),len(warned),necessary) == (899,779,627)
    return dict(nuScenes_L2_m=visual, nuScenes_columns=["正常输入","跨场景换图","图像清零"],
                old_baselines=historical,
                deletion_m=deleted, legacy_std=sigma, legacy_imitation_overlap=share,
                TTC=dict(degraded=len(ttc), warned=len(warned), EP_necessary=necessary))


def main():
    style()
    FIG.mkdir(exist_ok=True, parents=True)
    FILES.clear()
    original = read(OUT/"summary.json")
    for path, digest in original["inputs"].items():
        assert sha(Path(path)) == digest, path
    data = load(OUT/"val.npz")
    test, val = navtest(), validation(data)
    stats, groups = tracking(data, load(A/"anchor_val.npz"))
    for k, d in [("navtest", test), ("val", val), ("tracking", stats)]:
        assert d == original[k], f"Mismatch on {k}. Check data provenance before re-plotting."
    audit = read(LIST/"val_audit.json")
    assert audit["covered"] == len(data["tokens"]) == 18179 and audit["logs"] == 214
    assert audit["manifest_sha256"] == read(A/"summary.json")["val_manifest"]
    np.testing.assert_allclose(audit["oracle"]["PDMS"],val["all"]["depth_candidates"]["oracle"],atol=1e-10)
    for k, value in audit["native"].items():
        np.testing.assert_allclose(val["all"]["native"][k],value,rtol=0,atol=1e-9)
    result = cross_checks()
    result["listwise_val_oracle"] = audit["oracle"]
    overview(test)
    attribution()
    scorer(val, audit["oracle"])
    zero_and_gap(val)
    result["cases"] = cases(data)
    fields(data)
    cdf(groups,stats)
    assert len(FILES) == 7
    sources = [OUT/"summary.json", Path(__file__).resolve().relative_to(Path.cwd()), LIST/"val_audit.json",
        Path("work_dirs/phase0/baselines.json"), Path("work_dirs/phase0/zero_audit.json"),
        LIST/"val_diagnostics/safety_metrics.csv", FB.parent/"probe_initial/summary.json",
        LIST/"val_diagnostics/degradation_frames.csv", FB/"3018.npz", FB/"summary.json",
        FB.parent/"scores/summary.json", *(BLIND/name/"summary.json" for name in OLD_NAMES),
        *(OLD/name/f for name in OLD_NAMES for f in ("summary.json","maps_3018.npz","aggregate.npz"))]
    result["sha256"] = {str(p):sha(p) for p in [*sources, *FILES]}
    (OUT/"planner_information.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+"\n")
    print(f"Verified navtest, validation, tracking and intervention data. Rendered {len(FILES)} charts.")


if __name__ == "__main__":
    main()
