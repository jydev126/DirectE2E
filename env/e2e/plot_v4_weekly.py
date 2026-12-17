"""Generate the four inline figures in reports/weekly/2026-12-14_v4_weekly.md.

From the repository root: python -m env.e2e.plot_v4_weekly
Requires NumPy, Matplotlib, a Chinese font, Poppler and the two public papers
listed below in temp/v4_weekly/. No model inference or simulator is involved.
"""
import csv
import io
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from env.e2e.plot_physical_brief import A, CASES, E, OUT, case_data, load, read, rings, sha, tracking
from env.e2e.plot_planner_information import BLUE, GREY, GRID, INK, MINT, RED, SLATE, TEAL, band, txt
from env.e2e.summarize_navsim_epdms import check_rows

FIG = Path("figure/e2e/v4_weekly")
TMP = Path("temp/v4_weekly")
NAV = E / "navsim_v4_kinematic/navtest"
EP = NAV / "epdms_epoch_8"
V4 = "v4_epoch_8"
PAPERS = {
    "icra09-chomp": (
        "https://mzucker.github.io/swarthmore/papers/icra09-chomp.pdf",
        "242542ec748ae45abc700f0532010bb0729b4d45bf1b6d35b3e3d5c0756f1422"),
    "wolf2008": (
        "https://authors.library.caltech.edu/records/b6f0f-zz238/files/"
        "Wolf2008p88342008_Ieee_International_Conference_On_Robotics_And_Automation_Vols_1-9.pdf?download=1",
        "ccce813a7765e6cf8e2c9f9994aa585457dac1a0c0c6db46d720244f6779310f"),
}


def style():
    family = next(n for n in ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei",
                              "Droid Sans Fallback") if n in font_manager.get_font_names())
    font = next(t for t in font_manager.fontManager.ttflist if t.name == family)
    # Static weights avoid the thin default instance of the system variable collection.
    if font.fname.endswith("-VF.ttc"):
        from fontTools import subset
        from fontTools.ttLib import TTFont
        from fontTools.varLib.instancer import instantiateVariableFont
        for weight in (400, 700):
            path = TMP / f"sc-{weight}.ttf"
            face = TTFont(font.fname, fontNumber=font.index)
            for table in ("VORG", "VVAR", "vhea", "vmtx"):
                if table in face:
                    del face[table]
            sub = subset.Subsetter()
            sub.populate(text=Path(__file__).read_text() + "−×≥–")
            sub.subset(face)
            instantiateVariableFont(face, {"wght": weight}, inplace=True)
            face.save(path)
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({"font.family": ["DejaVu Sans", family], "font.size": 13,
                         "text.color": INK, "axes.labelcolor": SLATE, "axes.axisbelow": True,
                         "axes.edgecolor": GRID, "xtick.color": SLATE, "ytick.color": SLATE,
                         "xtick.major.size": 0, "ytick.major.size": 0, "grid.color": GRID,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 200})


def canvas(height, title, scope):
    fig = plt.figure(figsize=(14, height))
    txt(fig, .024, 1-.36/height, title, INK, 20, True)
    txt(fig, .977, 1-.36/height, scope, SLATE, 12.5, ha="right")
    band(fig, (.024, 1-.69/height, .953, .015/height), GRID)
    return fig


def save(fig, name):
    fig.savefig(FIG / (name + ".png"), facecolor="white")
    plt.close(fig)


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def overview(summary):
    names = {V4: "V4  ·  Ep8", "v2a": "V2-A", "base": "Base", "v3": "V3-A", "listwise": "Listwise"}
    for metric in ("pdms_v1", "EPDMS"):
        assert max(summary, key=lambda k: float(summary[k][metric])) == V4
    assert min(summary, key=lambda k: int(summary[k]["zero_count"])) == V4
    f = canvas(5.65, "V4 的 PDMS 和 EPDMS 均最高，零分帧最少", "NAVSIM  /  navtest     12,146 帧")
    txt(f, .026, .789, "模型", SLATE, 13, True)
    txt(f, .690, .789, "EPDMS 零分率", SLATE, 13, True)
    txt(f, .973, .789, "帧数", SLATE, 13, True, "right")
    f.legend(handles=[Line2D([], [], ls="", marker="o", ms=9, mfc=fc, mec=c, mew=2, label=name)
                      for c, fc, name in [(BLUE, "white", "v1.1  PDMS"), (TEAL, TEAL, "v2  EPDMS")]],
             ncol=2, loc="center", bbox_to_anchor=(.388, .789), handlelength=1, handletextpad=.55)
    bottom, height = .109, .615
    score = f.add_axes([.144, bottom, .512, height], facecolor="none")
    zero = f.add_axes([.69, bottom, .215, height], facecolor="none")
    band(f, (.015, bottom+height*.8, .97, height/5), MINT)
    for axis in (score, zero):
        axis.set(yticks=[], ylim=(-.5, 4.5))
        axis.spines[:].set_visible(False)
        axis.tick_params(pad=8, labelsize=12)
        axis.grid(axis="x", lw=.8)
    score.set(xlim=(82, 91.45), xticks=[82, 84, 86, 88, 90])
    zero.set(xlim=(0, 9.8), xticks=[0, 2, 4, 6, 8], xticklabels=["0", "2%", "4%", "6%", "8%"])
    for i, (k, name) in enumerate(names.items()):
        y = 4-i
        pos = bottom + height*(y+.5)/5
        r = summary[k]
        p, e, z = [float(r[m])*100 for m in ("pdms_v1", "EPDMS", "zero_rate")]
        n = int(r["zero_count"])
        np.testing.assert_allclose(n, z*12146/100)
        color = TEAL if k == V4 else RED if k == "listwise" else GREY
        txt(f, .026, pos, name, TEAL if k == V4 else INK, 14, True)
        score.plot([e, p], [y, y], color=color, lw=2, zorder=2)
        if k == "listwise":
            score.text((p+e)/2, y, f"  {e-p:.2f} 分  ".replace("-", "−"), color=RED, weight="bold",
                       ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0))
        for v, c, fc, off, side in [(p, BLUE, "white", 10, "left"), (e, TEAL, TEAL, -10, "right")]:
            score.plot(v, y, marker="o", ms=9, mfc=fc, mec=c, mew=2, zorder=3)
            score.annotate(f"{v:.2f}", (v, y), (off, 0), textcoords="offset points", va="center",
                           ha=side, color=c, weight="bold" if k == V4 else "normal", fontsize=13.5)
        zero.barh(y, z, color=color, height=.34)
        zero.text(z+.26, y, f"{z:.2f}%", va="center", color=color if k in (V4, "listwise") else INK,
                  weight="bold" if k in (V4, "listwise") else "normal")
        txt(f, .973, pos, f"{n:,}", INK, 13.5, k == V4, "right")
    save(f, "fig1_overview")


def excerpt(name, page, dpi, xywh):
    """Render just the published axes at four times the reference page resolution."""
    path = TMP / (name + ".pdf")
    url, expected = PAPERS[name]
    if not path.exists() or sha(path) != expected:
        raise ValueError(f"Expected {path} from {url}")
    x, y, w, h = [str(v*4) for v in xywh]
    png = subprocess.check_output(["pdftoppm", "-png", "-singlefile", "-r", str(dpi*4),
                                   "-f", str(page), "-l", str(page), "-x", x, "-y", y,
                                   "-W", w, "-H", h, str(path)])
    return plt.imread(io.BytesIO(png), format="png")


def potentials():
    f = canvas(6.85, "从避障势场到可微的规划损失", "V3-A  /  训练监督")
    for x, title, source in [
        (.024, "有符号距离与避障代价", "Ratliff et al.   ·   ICRA 2009   ·   CHOMP，图 2"),
        (.528, "前车后方的避险势场", "Wolf & Burdick   ·   ICRA 2008   ·   图 3 下半部、图 5")]:
        txt(f, x, .838, title, INK, 16, True)
        txt(f, x, .773, source, SLATE, 12)
    band(f, (.498, .195, .001, .673), GRID)
    for box, image in [
        ((.035, .29, .434, .428), excerpt("icra09-chomp", 3, 110, (511, 80, 309, 149))),
        ((.53, .492, .43, .235), excerpt("wolf2008", 4, 110, (81, 627, 381, 151))),
        ((.53, .291, .43, .175), excerpt("wolf2008", 5, 90, (71, 660, 307, 99)))]:
        ax = f.add_axes(box)
        ax.imshow(image)
        ax.set_axis_off()
    txt(f, .024, .224, "越接近障碍物，代价越高。净距达到 ε 后，代价为零。", SLATE, 12.4)
    txt(f, .528, .224, "车尾的等势线向后延伸，引导后车提前减速或变道。", SLATE, 12.4)
    band(f, (.024, .031, .953, .125), MINT)
    txt(f, .5, .094, "传统离线轨迹优化    →    计算全部 64 条候选轨迹的可微损失    →    梯度反传至 BEV 特征",
        TEAL, 14.4, True, "center")
    save(f, "fig_v3_potential_refs")


def road_panel(ax, d, zoom):
    t, xy = int(d["t"]), d["xy"]
    ax.set_facecolor("#D3DFE7")
    for hole, points in rings(d["area"]):
        ax.add_patch(Polygon(points, fc="#FBFCFD" if not hole else "#D3DFE7", ec=GREY, lw=1))
    for j, color in enumerate((BLUE, RED)):
        ax.plot(*xy[j].T, c=color, ls="--" if j else "-", lw=1.9)
        ax.add_patch(Polygon(d["corners"][j, t], lw=1.55, ec=color, fc=color+"19"))
    ax.scatter(*xy[0, 5::5].T, s=25, color=BLUE, zorder=5)
    bad = d["corners"][1, t, d["bad"][1, t]]
    assert len(bad) and not d["bad"][0].any() and not d["bad"][1, :t].any()
    ax.scatter(*bad.T, marker="X", color=RED, edgecolor="white", s=95, lw=.85, zorder=7)
    if zoom:
        cx, cy = d["corners"][:, t].mean((0, 1))
        ax.set(xlim=(cx-4.25, cx+4.25), ylim=(cy-3.95, cy+3.95))
    else:
        # Keep road and car outlines undistorted. Both views are in the same ego frame.
        far = xy[0, -1, 0] > 30
        ax.set(xlim=(-2, 54) if far else (-1, 26), ylim=(-12, 17) if far else (-5.6, 8.4))
    ax.set_aspect("equal", adjustable="box")
    ax.set(xticks=[], yticks=[])
    ax.spines[:].set_visible(True)


def kinematics():
    data = load(OUT / "val.npz")
    stats, groups = tracking(data, load(A / "anchor_val.npz"))
    f = canvas(7.65, "开环航点在路内，闭环跟踪时车角越界", "NAVSIM  /  navtrain 验证集")
    txt(f, .024, .852, "A    V3-A 的两次跟踪出界", INK, 15.5, True)
    txt(f, .53, .852, "B    闭环位置误差的累计分布", INK, 15.5, True)
    band(f, (.504, .053, .001, .82), GRID)
    for i, (token, scene) in enumerate(zip(CASES, ("高速弯道", "直行路段"))):
        d = case_data(data, token)
        dx, dy = d["xy"][0, -1] - d["xy"][0, -6]
        diff = np.arctan2(dy, dx) - d["yaw"][0, -1]
        deg = abs(np.degrees(np.angle(np.exp(1j*diff))))
        y = .77-i*.337
        txt(f, .024, y, f"{scene}   {d['speed']:.1f} m/s", INK, 13.5, True)
        txt(f, .308, y, f"末段夹角 {deg:.1f}°", SLATE, 12, ha="right")
        txt(f, .403, y, f"首次越界   {int(d['t'])/10:.1f} s", RED, 12.2, True, "center")
        road_panel(f.add_axes([.024, y-.302, .284, .27]), d, False)
        road_panel(f.add_axes([.322, y-.302, .162, .27]), d, True)
    handles = [Line2D([], [], color=BLUE, lw=2, marker="o", label="开环航点"),
               Line2D([], [], color=RED, lw=2, ls="--", label="闭环跟踪"),
               Line2D([], [], color=RED, ls="", marker="X", ms=9, label="越界车角")]
    f.legend(handles=handles, ncol=3, loc="center", bbox_to_anchor=(.252, .092),
             columnspacing=1.15, handletextpad=.55, handlelength=1.9, fontsize=12.3)
    txt(f, .024, .036, "末段夹角取最后 0.5 秒的位移方向与末点车头朝向之差。", SLATE, 11.3)
    txt(f, .53, .772, "同一批 500 帧，每帧 64 条候选，每条轨迹 41 个状态", SLATE, 12.4)
    ax = f.add_axes([.585, .317, .382, .408])
    ax.set(xlim=(0, 8), ylim=(0, 102), xticks=range(9), yticks=[0, 25, 50, 75, 100],
           yticklabels=["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("逐状态位置误差（m）", labelpad=5, fontsize=12)
    ax.grid(lw=.8)
    ax.tick_params(labelsize=11.5, pad=6)
    ax.axhline(50, ls="--", lw=1.1, color=GREY)
    names = [("control", "V4 控制锚点（未训练）", TEAL),
             ("v3", "V3-A 候选（已训练）", BLUE), ("static", "旧静态锚点（未训练）", GREY)]
    for i, (k, label, color) in enumerate(names):
        errors = groups[k][..., 0]
        assert errors.shape == (500, 64, 41)
        median = stats[k]["position"][0]
        grid = np.linspace(0, 8, 2001)
        ax.plot(grid, np.searchsorted(np.sort(errors.ravel()), grid, side="right")*100/errors.size,
                color=color, lw=2.55)
        ax.scatter(median, 50, color=color, s=78, edgecolor="white", zorder=5, lw=1)
        y = .162-i*.057
        band(f, (.55, y-.003, .031, .006), color)
        txt(f, .594, y, label, color, 12.5, True)
        txt(f, .968, y, f"中位数   {median:.2f} m", color, 12.5, True, "right")
    save(f, "fig2_kinematics")


def diagnostics(summary):
    v4 = rows(EP / "v4_epoch_8.csv")
    with np.load(EP / "predictions.npz") as ref:
        _, stats, losses, _ = check_rows(v4, ref, list(ref["methods"]).index(V4))
    for key in ("EPDMS", "EC", "zero_count", "pdms_v1"):
        np.testing.assert_allclose(stats[key], float(summary[V4][key]))
    np.testing.assert_allclose(sum(losses.values()), 1-stats["EPDMS"], atol=1e-12)
    v3 = {r["token"]: r for r in rows(E / "navsim_epdms_navtest/v3.csv")}
    meta = {r["token"]: r for r in rows(NAV / "epoch_8/top1.csv")}
    selected = {r["token"]: r["selected"] for r in v4}
    assert len(selected) == len(v4) == 12146 and selected.keys() == meta.keys() == v3.keys()
    by_speed = [[] for _ in range(4)]
    # Rows: same, switched. Columns: EC failed, EC passed. No previous frame means no EC.
    pairs = np.zeros((2, 2), dtype=int)
    for r in v4:
        token, prev = r["token"], r["previous_token"]
        assert meta[token]["log"] == v3[token]["log_name"] == r["log_name"]
        assert meta[token]["selected"] == r["selected"]
        idx = np.searchsorted([.5, 5., 10.], float(meta[token]["speed"]), side="right")
        by_speed[idx].append((float(v3[token]["EPDMS"]), float(r["EPDMS"])))
        if prev:
            pairs[int(selected[prev] != selected[token]), int(float(r["EC"]))] += 1
    assert pairs.sum() == stats["ec_pairs"]
    np.testing.assert_allclose(pairs[:, 1].sum()/pairs.sum(), stats["EC"])
    scores = np.array([np.mean(g, axis=0) for g in by_speed])
    saved = read(EP / "diagnostics.json")["speed_m_s"]
    for i, k in enumerate(("<0.5", "0.5–5", "5–10", "≥10")):
        assert len(by_speed[i]) == saved[k]["frames"]
        np.testing.assert_allclose(scores[i], [saved[k][m]["epdms"] for m in ("v3", V4)], atol=1e-12)
    return scores*100, {k: v*100 for k, v in losses.items()}, pairs


def breakdown(scores, losses, pairs):
    gain = scores[:, 1]-scores[:, 0]
    failed = pairs[:, 0].sum()
    share = pairs[:, 0]/failed
    f = canvas(6.45, f"高速段提升 {gain[-1]:.2f} 分，近八成 EC 失败发生在切换锚点时",
               "NAVSIM  /  navtest     V4 第 8 轮")
    for x in (.366, .698):
        band(f, (x, .06, .001, .79), GRID)
    txt(f, .024, .808, "A    分速段 EPDMS", INK, 15.2, True)
    txt(f, .386, .808, f"B    距满分还差 {sum(losses.values()):.2f} 分", INK, 15.2, True)
    txt(f, .718, .808, "C    EC 失败时的锚点选择", INK, 15.2, True)
    for x, color, name in [(.024, BLUE, "V3-A"), (.122, TEAL, "V4")]:
        band(f, (x, .711, .019, .024), color)
        txt(f, x+.026, .724, name, INK, 12)
    txt(f, .347, .724, "分差", SLATE, 12, ha="right")
    bottom, height = .148, .514
    ax = f.add_axes([.097, bottom, .18, height])
    ax.set(xlim=(0, 100), ylim=(-.5, 3.5), xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    for i, (speed, values) in enumerate(zip(("<0.5", "0.5–5", "5–10", "≥10"), scores)):
        y = 3-i
        pos = bottom+height*(y+.5)/4
        txt(f, .085, pos, speed, INK, 12.3, i == 3, "right")
        for j, color in enumerate((BLUE, TEAL)):
            cy = y+.183 if j == 0 else y-.183
            ax.barh(cy, 100, color="#EFF3F6", height=.327)
            ax.barh(cy, values[j], color=color, height=.327)
            ax.text(values[j]-3, cy, f"{values[j]:.2f}", ha="right", va="center",
                    color="white", fontsize=11.6, weight="bold")
        if i == 3:
            band(f, (.283, pos-.036, .071, .072), MINT)
        txt(f, .347, pos, f"{gain[i]:+.2f}", TEAL if i == 3 else SLATE, 12.6, i == 3, "right")
    txt(f, .024, .082, "按初速分组（m/s），共 12,146 帧", SLATE, 11.7)

    txt(f, .386, .724, "各项对总失分的贡献（分）", SLATE, 12.1)
    labels = {"EP": "行驶进度 EP", "multipliers": "乘法项合计", "EC": "跨帧舒适 EC",
              "LK": "车道保持 LK", "TTC": "碰撞时间 TTC", "HC": "历史舒适 HC"}
    for i, (key, label) in enumerate(labels.items()):
        y = bottom+height*(5.5-i)/6
        color = RED if key == "EC" else GREY
        txt(f, .386, y, label, RED if key == "EC" else INK, 12.1, key == "EC")
        bar = .117*losses[key]/max(losses.values())
        band(f, (.508, y-.0158, bar, .0316), color)
        txt(f, .678, y, f"{losses[key]:.2f}", RED if key == "EC" else INK, 12.5, key == "EC", "right")
    txt(f, .386, .082, "乘法项含 NC、DAC、DDC 和 TLC", SLATE, 11.7)

    txt(f, .718, .724, f"{pairs.sum():,} 对相邻帧中，{failed:,} 对未通过 EC", SLATE, 12)
    ax = f.add_axes([.718, .282, .258, .414])
    ax.pie(share[::-1], startangle=90, counterclock=False, colors=[RED, "#ABC0CE"],
           wedgeprops={"width": .235, "edgecolor": "white", "linewidth": 2})
    ax.text(0, .112, f"{share[1]:.1%}", fontsize=19.5, weight="bold", ha="center", va="center", color=RED)
    ax.text(0, -.239, "切换锚点", fontsize=12.4, ha="center", va="center")
    for x, align, name in [(.718, "left", "相邻帧"), (.835, "right", "失败对数"), (.902, "right", "失败占比"),
                           (.978, "right", "组内失败率")]:
        txt(f, x, .258, name, SLATE, 10.7, ha=align)
    band(f, (.718, .224, .26, .002), GRID)
    for i, label in enumerate(("同锚点", "切换锚点")):
        y = .086+.09*i
        band(f, (.718, y-.012, .011, .024), RED if i else "#ABC0CE")
        txt(f, .737, y, label, INK, 11.3)
        txt(f, .835, y, f"{pairs[i, 0]:,}", INK, 11.5, ha="right")
        txt(f, .902, y, f"{share[i]:.1%}", RED if i else INK, 11.5, True, "right")
        txt(f, .978, y, f"{pairs[i, 0]/pairs[i].sum():.1%}", INK, 11.5, ha="right")
    save(f, "fig3_v4_breakdown")


if __name__ == "__main__":
    TMP.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    summary = {r["model"]: r for r in rows(EP / "summary.csv")}
    overview(summary)
    potentials()
    kinematics()
    breakdown(*diagnostics(summary))
