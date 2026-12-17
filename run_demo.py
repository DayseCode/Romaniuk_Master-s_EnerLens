"""Runs the three scenarios, produces all figures and exports results.json."""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Rectangle, FancyBboxPatch, FancyArrowPatch
from matplotlib.path import Path
from scenarios import *

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 100})
OUT = "figs"
os.makedirs(OUT, exist_ok=True)
EPC_COL = ["#00873d", "#4aa23a", "#b4cf2a", "#f2e21b", "#f4b11c", "#ec7a1c", "#d7261e"]

CASES = {"S1": case_s1(), "S2": case_s2(), "S3": case_s3()}
RES = {k: compute_case(c, CLIM) for k, c in CASES.items()}


# ----------------------------------------------------------------------------- Sankey
def sankey(ax, links, columns, colors, unit_label="kWh/year", gap_frac=0.055, label_min=0.0):
    flows = {}
    for s, t, v in links:
        flows[(s, t)] = flows.get((s, t), 0) + v
    out_t, in_t = {}, {}
    for (s, t), v in flows.items():
        out_t[s] = out_t.get(s, 0) + v
        in_t[t] = in_t.get(t, 0) + v
    val = {n: max(out_t.get(n, 0), in_t.get(n, 0)) for n in set(out_t) | set(in_t)}
    col_tot = [sum(val[n] for n in col if n in val) for col in columns]
    ncount = [sum(1 for n in col if n in val) for col in columns]
    scale_den = max(col_tot[i] + gap_frac * max(col_tot) * (ncount[i] - 1) for i in range(len(columns)))
    k = 1.0 / scale_den
    gap = gap_frac * max(col_tot) * k
    pos = {}
    xs = np.linspace(0, 1, len(columns))
    w = 0.035
    for ci, col in enumerate(columns):
        nodes = [n for n in col if n in val]
        total_h = sum(val[n] * k for n in nodes) + gap * (len(nodes) - 1)
        y = (1.0 - total_h) / 2 + total_h
        for n in nodes:
            h = val[n] * k
            pos[n] = [xs[ci], y - h, h]
            y -= h + gap
    order = {n: i for col in columns for i, n in enumerate(col)}
    out_off = {n: 0.0 for n in pos}
    in_off = {n: 0.0 for n in pos}
    # draw links (sorted to limit crossings)
    for (s, t), v in sorted(flows.items(), key=lambda kv: (order[kv[0][0]], order[kv[0][1]])):
        h = v * k
        x0, x1 = pos[s][0] + w, pos[t][0]
        y0t = pos[s][1] + pos[s][2] - out_off[s]
        out_off[s] += h
        pos_t_top = pos[t][1] + pos[t][2] - in_off[t]
        in_off[t] += h
        xm = (x0 + x1) / 2
        verts = [(x0, y0t), (xm, y0t), (xm, pos_t_top), (x1, pos_t_top),
                 (x1, pos_t_top - h), (xm, pos_t_top - h), (xm, y0t - h), (x0, y0t - h), (x0, y0t)]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO,
                 Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
        c = colors.get(t if t in colors else s, "#bbbbbb")
        ax.add_patch(PathPatch(Path(verts, codes), fc=c, ec="none", alpha=0.45))
    grand = max(col_tot)
    for n, (x, y, h) in pos.items():
        ax.add_patch(Rectangle((x, y), w, h, fc=colors.get(n, "#555"), ec="none"))
        share = 100 * val[n] / grand
        pct = "<1" if share < 1 else f"{share:.0f}"
        txt = f"{n}\n{val[n]:,.0f} ({pct} %)"
        if x >= 0.99:
            ax.text(x + w + 0.012, y + h / 2, txt.replace("\n", " — "), va="center", ha="left", fontsize=8.5)
        elif x <= 0.01:
            ax.text(x - 0.012, y + h / 2, txt, va="center", ha="right", fontsize=9)
        else:
            ax.text(x + w + 0.01, y + h / 2, txt.replace("\n", " "), va="center", ha="left", fontsize=7.3,
                    bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8), zorder=5)
    ax.set_xlim(-0.2, 1.42)
    ax.set_ylim(-0.02, 1.04)
    ax.axis("off")


SK_COL = {
    "Natural gas": "#d9822b", "Electricity": "#2f6db5", "Ambient heat": "#7fb8d8",
    "Space heating": "#c9593f", "Hot water": "#e0a030", "Cooking": "#8e7cc3",
    "Heating auxiliaries": "#5f8fbf", "Lighting": "#5f8fbf", "Appliances (active)": "#5f8fbf",
    "Standby loads": "#c0272d",
    "Loss: Walls": "#e07b6a", "Loss: Roof": "#e69a8a", "Loss: Floor": "#d98c7d",
    "Loss: Windows & doors": "#cf6a58", "Loss: Thermal bridges": "#f0b3a6", "Loss: Ventilation": "#eba392",
    "Loss: heating system": "#a8a8a8", "Loss: DHW system": "#b9b9b9",
    "Useful hot water": "#3f9f5f", "Useful cooking": "#3f9f5f", "Useful light & appliances": "#3f9f5f",
    "Auxiliary electricity": "#7fa9d0", "Standby (parasitic)": "#c0272d",
}
SK_COLUMNS = [
    ["Natural gas", "Electricity", "Ambient heat"],
    ["Space heating", "Hot water", "Cooking", "Heating auxiliaries", "Lighting", "Appliances (active)", "Standby loads"],
    ["Loss: Walls", "Loss: Roof", "Loss: Floor", "Loss: Windows & doors", "Loss: Thermal bridges",
     "Loss: Ventilation", "Loss: heating system", "Loss: DHW system", "Useful hot water", "Useful cooking",
     "Useful light & appliances", "Auxiliary electricity", "Standby (parasitic)"],
]


def draw_sankey(key, fname, title):
    c, r = CASES[key], RES[key]
    links = build_flows(r, c)
    assert check_conservation(links)
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    sankey(ax, links, SK_COLUMNS, SK_COL)
    ax.set_title(title, fontsize=9.5, loc="left")
    fig.text(0.01, 0.01, "Values in kWh/year (share of total delivered + ambient energy).", fontsize=7, color="#555")
    fig.tight_layout()
    fig.savefig(f"{OUT}/{fname}", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- Fig: pipeline
def fig_architecture():
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)

    def box(x, y, w, h, text, fc="#e8eef7", ec="#3b5b8c", fs=8, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=1, color="#333"))

    box(2, 46, 24, 11, "INPUT DATA\n(dwelling, envelope, systems,\nappliance inventory, tariffs)", fc="#fff3d6", ec="#b58a1b")
    box(2, 28, 24, 11, "Smart-meter time series\n(15-min power, W)\n[synthetic / measured]", fc="#fff3d6", ec="#b58a1b")
    box(34, 46, 28, 11, "MODULE 1: Heat balance\nQ_T, Q_V, gains, η_gn, Q_H,nd", bold=False)
    box(34, 31, 28, 11, "MODULE 2: Delivered energy\nheating, DHW, lighting,\nappliances, auxiliaries")
    box(34, 14, 28, 11, "MODULE 3: Standby analysis\ninventory + baseload estimator", fc="#fde6e6", ec="#b83a3a")
    box(70, 46, 28, 11, "MODULE 4: EPC & indicators\nEP, class A–G, primary energy, CO₂")
    box(70, 31, 28, 11, "MODULE 5: Sankey builder\nflows + conservation check")
    box(70, 14, 28, 11, "MODULE 6: Techno-economics\nSPP, NPV, ROI, CO₂ saving", fc="#e3f3e6", ec="#3b8c4b")
    box(34, 0.5, 64, 8, "OUTPUT: tables, EPC label, Sankey diagram, ranked measures (CSV / PNG; later – UI prototype)",
        fc="#eeeeee", ec="#666666")
    arrow(26, 51, 34, 51); arrow(48, 46, 48, 42); arrow(62, 51, 70, 51)
    arrow(62, 36, 70, 36); arrow(62, 40, 70, 48); arrow(26, 33, 34, 20)
    arrow(14, 46, 14, 39); arrow(14, 46, 34, 37)
    arrow(48, 31, 48, 25); arrow(84, 31, 84, 25); arrow(84, 46, 84, 42)
    arrow(62, 19, 70, 19); arrow(48, 14, 48, 8.5); arrow(84, 14, 84, 8.5)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_architecture.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- Fig: EPC scale
def fig_epc():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    th = EPC_THRESHOLDS["1-3"]
    lo = [0] + th
    hi = th + [520]
    for i, cl in enumerate(CLASSES):
        ax.barh(0, hi[i] - lo[i], left=lo[i], color=EPC_COL[i], height=0.5, ec="white")
        ax.text((lo[i] + hi[i]) / 2 if i < 6 else (lo[i] + 500) / 2, 0, cl, ha="center", va="center",
                fontweight="bold", color="white" if i in (0, 6) else "black")
    for j, (k, r) in enumerate(RES.items()):
        ax.annotate(f"{k}: {r['ep']:.0f}", xy=(min(r["ep"], 515), 0.25), xytext=(min(r["ep"], 480), 0.55 + 0.0 * j),
                    ha="center", fontsize=8, arrowprops=dict(arrowstyle="-|>", color="black"))
    ax.set_xlim(0, 520)
    ax.set_ylim(-0.4, 1.0)
    ax.set_yticks([])
    ax.set_xlabel("EP = EP_H + EP_DHW, kWh/(m²·year)")
    ax.set_title("EPC scale for 1–3-storey dwellings (Order 169, Annex 11)", fontsize=9, loc="left")
    ax.spines["left"].set_visible(False)
    ax2 = axes[1]
    names = list(RES)
    h = [RES[k]["ep_h"] for k in names]
    d = [RES[k]["ep_dhw"] for k in names]
    ax2.bar(names, h, color="#c9593f", label="Heating")
    ax2.bar(names, d, bottom=h, color="#e0a030", label="Hot water")
    for i, k in enumerate(names):
        ax2.text(i, h[i] + d[i] + 6, f"{RES[k]['ep']:.0f}\nclass {RES[k]['epc']}", ha="center", fontsize=8)
    ax2.set_ylim(0, 540)
    ax2.set_ylabel("kWh/(m²·year)")
    ax2.legend(frameon=False, fontsize=8)
    ax2.set_title("Structure of EP", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_epc.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- Fig: losses
def fig_losses():
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    cats = ["Walls", "Roof", "Floor", "Windows & doors", "Thermal bridges", "Ventilation"]
    cols = ["#e07b6a", "#e69a8a", "#d98c7d", "#cf6a58", "#f0b3a6", "#eba392"]
    names = list(CASES)
    bottoms = np.zeros(len(names))
    for cat, col in zip(cats, cols):
        vals = []
        for k in names:
            c, r = CASES[k], RES[k]
            hb = r["hb"]
            v = 0.0
            for e in c.building.elements:
                key = {"wall": "Walls", "roof": "Roof", "floor": "Floor", "window": "Windows & doors", "door": "Windows & doors"}[e.kind]
                if key == cat:
                    v += hb["q_el"][e.name]
            if cat == "Thermal bridges":
                v = hb["q_tb"]
            if cat == "Ventilation":
                v = hb["q_v"]
            vals.append(v / c.building.a_f)
        ax.bar(names, vals, bottom=bottoms, color=col, label=cat, width=0.55)
        bottoms += np.array(vals)
    for i, k in enumerate(names):
        hb, a = RES[k]["hb"], CASES[k].building.a_f
        ax.text(i, bottoms[i] + 4, f"Q_loss = {hb['q_loss']/a:.0f}\nQ_H,nd = {hb['q_nd']/a:.0f}", ha="center", fontsize=8)
    ax.set_ylabel("Heat loss, kWh/(m²·season)")
    ax.set_ylim(0, 320)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_losses.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- standby
def fig_standby():
    c = CASES["S1"]
    sb = standby_report(c.appliances)
    sb = sb[sb.kwh_year > 0].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    cols = ["#c0272d" if f else "#999999" for f in sb.flagged]
    ax.bar(range(len(sb)), sb.kwh_year, color=cols)
    ax.set_xticks(range(len(sb)))
    short = {"Cable/satellite set-top box": "Set-top box", "Desktop PC + monitor + speakers": "Desktop PC",
             "Hi-fi audio system": "Hi-fi audio", "Phone chargers (3 pcs)": "Chargers (3)",
             "Vacuum cleaner + misc. small": "Vacuum/misc.", "Laptop + charger": "Laptop"}
    ax.set_xticklabels([short.get(n, n) for n in sb.device], fontsize=7.5, rotation=30, ha="right")
    ax.set_ylabel("Standby energy, kWh/year")
    ax2 = ax.twinx()
    ax2.plot(range(len(sb)), sb.cum_share_pct, color="#333", marker="o", ms=3)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Cumulative share, %")
    ax2.spines["right"].set_visible(True)
    ax.set_title("Standby loads of S1, ranked (red: P_sb > 1 W)", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_standby.png", dpi=200)
    plt.close(fig)


def baseload_results():
    c = CASES["S1"]
    load, truth_mean, truth_floor = simulate_load_profile(c.appliances)
    est_floor = estimate_baseload(load, q=0.10)
    nights = load[(load.index.hour >= 1) & (load.index.hour < 5)]
    est_mean = float(nights.mean())
    inv_sb = sum(a.p_standby for a in c.appliances if not a.continuous)
    router = [a.p_active for a in c.appliances if a.continuous and "router" in a.name.lower()][0]
    est_sb = est_floor - router
    fig, ax = plt.subplots(figsize=(8.0, 3.2))
    wk = load["2026-02-04":"2026-02-06 23:59"]
    ax.plot(wk.index, wk.values, color="#2f6db5", lw=0.8)
    ax.axhline(est_floor, color="#c0272d", ls="--", lw=1.2, label=f"Estimated floor load: {est_floor:.0f} W")
    ax.axhline(est_mean, color="#e0a030", ls=":", lw=1.2, label=f"Night mean (01–05 h): {est_mean:.0f} W")
    ax.set_ylabel("Power, W")
    ax.set_ylim(0, 700)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_baseload.png", dpi=200)
    plt.close(fig)
    return dict(truth_mean=truth_mean, truth_floor=truth_floor, est_floor=est_floor, est_mean=est_mean,
                inv_standby_w=inv_sb, est_standby_w=est_sb, router_w=router)


# ----------------------------------------------------------------------------- sensitivity
def fig_sens(df):
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    d = df.iloc[::-1]
    y = np.arange(len(d))
    ax.barh(y, d.d_low, color="#4a90c2", label="parameter −20 % (indoor T −2 K)")
    ax.barh(y, d.d_high, color="#d9822b", label="parameter +20 % (indoor T +2 K)")
    ax.set_yticks(y)
    ax.set_yticklabels(d.parameter, fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Change of EP, kWh/(m²·year)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_sensitivity.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- ROI
def roi_tables():
    c = CASES["S1"]
    ms = dict(sorted(measures_s1().items()))
    rows = [evaluate(c, [m], CLIM, ECO) for m in ms.values()]
    names = list(ms)
    packs = {
        "P1 Low-cost (M6+M7+M8)": [names[5], names[6], names[7]],
        "P2 Envelope (M1–M4)": names[:4],
        "P3 Gas retrofit (M1–M8)": [n for n in names if not n.startswith("M9")],
        "P4 Heat-pump retrofit (M1–M4, M6–M9)": [n for n in names if not n.startswith("M5")],
    }
    prow = [evaluate(c, [ms[x] for x in v], CLIM, ECO, label=k) for k, v in packs.items()]
    return pd.DataFrame(rows), pd.DataFrame(prow), packs


def fig_roi(single, pack):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    s = single.copy()
    s["short"] = s.measure.str.slice(0, 3).str.strip()
    s["label"] = s.measure
    s["spp_plot"] = s.spp_yr.fillna(40.0).clip(upper=40.0)
    s["nopay"] = s.spp_yr.isna() | (s.spp_yr > 40)
    s = s.sort_values("spp_plot")
    col = ["#3f9f5f" if v > 0 else "#c0272d" for v in s.npv_uah]
    ax.barh(range(len(s)), s.spp_plot, color=col)
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels(s.label, fontsize=7)
    for i, (v, npay) in enumerate(zip(s.spp_plot, s.nopay)):
        ax.text(v + 0.4, i, "no payback" if npay else f"{v:.1f}", va="center", fontsize=7)
    ax.set_xlim(0, 48)
    ax.set_xlabel("Simple payback, years (green: NPV > 0)")
    ax.invert_yaxis()
    ax2 = axes[1]
    base = RES["S1"]["ep"]
    labels = ["S1 base"] + [p.split(" ")[0] for p in pack.measure]
    eps = [base] + list(pack.ep_after)
    cls = [RES["S1"]["epc"]] + list(pack.epc_after)
    ax2.bar(labels, eps, color=[EPC_COL[CLASSES.index(c)] for c in cls])
    for i, (e, c) in enumerate(zip(eps, cls)):
        ax2.text(i, e + 6, f"{e:.0f}\n{c}", ha="center", fontsize=8)
    th = EPC_THRESHOLDS["1-3"]
    for t, cl in zip(th, CLASSES):
        ax2.axhline(t, color="#888", lw=0.4, ls="--")
    ax2.set_ylim(0, 520)
    ax2.set_ylabel("EP, kWh/(m²·year)")
    ax2.set_title("EP after packages (dashed: class limits)", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_roi.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    fig_architecture()
    fig_epc()
    fig_losses()
    draw_sankey("S1", "fig_sankey_s1.png", "Energy flows, S1 (old house): from delivered energy to useful energy and losses")
    draw_sankey("S2", "fig_sankey_s2.png", "Energy flows, S2 (retrofitted house)")
    fig_standby()
    bl = baseload_results()
    sens = sensitivity(CASES["S1"], CLIM)
    fig_sens(sens)
    single, pack, packs = roi_tables()
    fig_roi(single, pack)

    # ---- validation checks
    checks = {}
    # (1) energy conservation in Sankey flows
    checks["sankey_conservation"] = {k: bool(check_conservation(build_flows(RES[k], CASES[k]))) for k in CASES}
    # (2) independent hand calculation of S1 heating need
    c = CASES["S1"]
    k_ = 24 * CLIM.hdd / 1000
    H_T = sum(e.u * e.area * e.b for e in c.building.elements) + c.building.dU_tb * sum(e.area for e in c.building.elements)
    H_V = 0.34 * c.building.n_air * c.building.a_f * c.building.height
    Ql = (H_T + H_V) * k_
    Qg = c.building.q_int * c.building.a_f * CLIM.hours / 1000 + sum(
        e.area * e.g * 0.7 * 0.8 * CLIM.solar[e.orient] for e in c.building.elements if e.kind == "window")
    tau = 165000 * c.building.a_f / (3600 * (H_T + H_V))
    a = 1 + tau / 15
    g_ = Qg / Ql
    eta = (1 - g_ ** a) / (1 - g_ ** (a + 1))
    hand = Ql - eta * Qg
    checks["hand_check_S1"] = dict(model=RES["S1"]["hb"]["q_nd"], hand=hand,
                                   H_T=H_T, H_V=H_V, Ql=Ql, Qg=Qg, eta=eta, tau=tau)
    # (3) monotonicity: improving any single element never increases EP
    mono = True
    for m in measures_s1().values():
        if m.name.startswith(("M7", "M8")):
            continue
        mono &= evaluate(c, [m], CLIM, ECO)["d_ep"] >= -1e-9
    checks["monotonic_improvement"] = bool(mono)
    # (4) measure-interaction: package effect < sum of single effects
    ms_ = measures_s1()
    m1, m5 = ms_["M1 Wall insulation (150 mm)"], ms_["M5 Condensing boiler"]
    e1 = evaluate(c, [m1], CLIM, ECO)["d_e_kwh"]
    e5 = evaluate(c, [m5], CLIM, ECO)["d_e_kwh"]
    e15 = evaluate(c, [m1, m5], CLIM, ECO)["d_e_kwh"]
    checks["interaction"] = dict(M1_kwh=float(e1), M5_kwh=float(e5), sum_kwh=float(e1 + e5), combined_kwh=float(e15))
    # (5) EPC boundary tests
    checks["epc_boundaries"] = {str(x): epc_class(x, 2) for x in (65.9, 66, 118.9, 119, 231, 231.1)}

    def jd(df):
        return json.loads(df.to_json(orient="records"))
    out = dict(
        cases={k: dict(name=CASES[k].building.name, ep=RES[k]["ep"], epc=RES[k]["epc"], ep_h=RES[k]["ep_h"],
                       ep_dhw=RES[k]["ep_dhw"], q_nd_spec=RES[k]["q_nd_spec"], e_p_building=RES[k]["e_p_building"],
                       co2_building=RES[k]["co2_building"], e_total=RES[k]["e_total"], p_total=RES[k]["p_total"],
                       co2_total=RES[k]["co2_total"],
                       hb={x: (v if not isinstance(v, dict) else v) for x, v in RES[k]["hb"].items()},
                       table=jd(RES[k]["table"]), carriers=json.loads(by_carrier(RES[k]).to_json()))
               for k in CASES},
        standby=jd(standby_report(CASES["S1"].appliances)),
        standby_new=jd(standby_report(CASES["S2"].appliances)),
        baseload=bl, sensitivity=jd(sens), single=jd(single), packages=jd(pack),
        pack_members=packs, checks=checks,
    )
    json.dump(out, open("results.json", "w"), indent=1, default=float)
    print("done")
    print(json.dumps(checks, indent=1, default=float))
    print(pd.DataFrame(out["single"]).round(1).to_string())
    print(pack.round(1).to_string())
    print(bl)
