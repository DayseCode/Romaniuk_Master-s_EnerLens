"""
energy_audit_model.py
=====================
Computational model for an automated home energy audit.

Implements (i) a quasi-steady-state seasonal heat balance (degree-day method
in the spirit of EN ISO 13790 / DSTU B A.2.2-12), (ii) delivered-energy chain
for heating and DHW following Order No. 169/2018 of the Ministry of Regional
Development of Ukraine, (iii) EPC classification (Annex 11 of the Order),
(iv) primary energy and CO2, (v) standby-load analysis (inventory-based and
smart-meter-based), (vi) Sankey flow generation and (vii) a minimal
techno-economic module (SPP, NPV, ROI, CO2 saving).

All numerical defaults that are NOT taken from the Order are assumptions and
are marked "ASSUMPTION" in comments.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# 1. Constants
# --------------------------------------------------------------------------
GAS_KWH_PER_M3 = 9.3          # ASSUMPTION: net calorific value, kWh per m3
C_WATER = 4.186               # kJ/(kg*K)
RHO_C_AIR = 0.34              # Wh/(m3*K), volumetric heat capacity of air

# Primary-energy factors and CO2 coefficients: Order 169, Annex 10.
# Prices: household tariffs valid for the 2026/27 heating season.
CARRIERS = {
    "gas":         {"f_p": 1.1, "k_co2": 220.0, "price": 7.96 / GAS_KWH_PER_M3},  # UAH/kWh
    "electricity": {"f_p": 2.3, "k_co2": 420.0, "price": 4.32},                   # UAH/kWh
    "ambient":     {"f_p": 0.0, "k_co2": 0.0,   "price": 0.0},                    # heat-pump source
}

# EPC class upper bounds A..F, kWh/(m2*year); G above the last value.
# Order 169, Annex 11, residential buildings.
EPC_THRESHOLDS = {
    "1-3": [66, 119, 132, 165, 198, 231],
    "4+":  [44, 79, 87, 109, 131, 153],
}
CLASSES = list("ABCDEFG")

FRAME_FACTOR = 0.70   # ASSUMPTION: glazed fraction of a window
SHADING_FACTOR = 0.80  # ASSUMPTION: average shading reduction


# --------------------------------------------------------------------------
# 2. Data model
# --------------------------------------------------------------------------
@dataclass
class Climate:
    name: str = "Ivano-Frankivsk"
    t_int: float = 20.0          # indoor set-point, deg C
    season_days: int = 185       # ASSUMPTION: approximated from neighbouring stations
    t_ext_avg: float = 0.0       # ASSUMPTION: mean outdoor T in heating season, deg C
    # ASSUMPTION: seasonal solar irradiation on vertical surfaces, kWh/m2
    solar: dict = field(default_factory=lambda: {"S": 330.0, "E": 190.0, "W": 190.0, "N": 100.0})

    @property
    def hdd(self) -> float:
        """Heating degree-days, K*day."""
        return self.season_days * (self.t_int - self.t_ext_avg)

    @property
    def hours(self) -> float:
        return self.season_days * 24.0


@dataclass
class Element:
    name: str
    kind: str                     # wall | roof | floor | window | door
    area: float                   # m2
    u: float                      # W/(m2*K)
    b: float = 1.0                # temperature correction factor (unheated spaces, ground)
    orient: Optional[str] = None  # S/E/W/N for windows
    g: float = 0.0                # solar transmittance (windows)


@dataclass
class Building:
    name: str
    floors: int
    a_f: float                    # conditioned floor area, m2
    height: float                 # clear room height, m
    elements: list
    n_air: float                  # air change rate, 1/h
    dU_tb: float                  # thermal-bridge surcharge, W/(m2*K)
    occupants: int = 3
    c_m: float = 165000.0         # internal heat capacity, J/(m2*K), medium class
    q_int: float = 4.0            # internal gains, W/m2 (ASSUMPTION)


@dataclass
class HeatingSystem:
    carrier: str
    eta_gen: float                # seasonal generator efficiency (Order 169, Annex 1)
    eta_em: float                 # emission/control efficiency (Annex 3)
    eta_dis: float                # distribution efficiency
    aux_kwh: float                # auxiliary electricity (pumps, controls), kWh/year


@dataclass
class DHWSystem:
    carrier: str
    eta_gen: float
    liters_pp_day: float = 50.0   # ASSUMPTION: l per person per day at t_del
    t_del: float = 55.0
    t_cold: float = 10.0          # Order 169, eq. (29)
    loss_frac: float = 0.15       # storage + distribution losses, share of Q_nd
    draw_off_loss: float = 0.05   # Order 169, Annex 7 (single-family, no circulation)


@dataclass
class Lamp:
    group: str
    n: int
    watts: float
    h_day: float


@dataclass
class Appliance:
    name: str
    p_active: float               # W while in use (or average W if continuous)
    h_active: float               # h/day
    p_standby: float = 0.0        # W in standby / off-mode
    h_standby: Optional[float] = None   # h/day; None -> 24 - h_active
    continuous: bool = False      # always-on duty (fridge, router): not a standby load
    switchable: bool = False      # can be fully cut off by a switchable socket


@dataclass
class Case:
    building: Building
    heating: HeatingSystem
    dhw: DHWSystem
    lamps: list
    appliances: list
    cooking_carrier: str = "gas"
    cooking_kwh_pp: float = 450.0  # ASSUMPTION: kWh per person per year


# --------------------------------------------------------------------------
# 3. Heat balance
# --------------------------------------------------------------------------
def heat_balance(b: Building, clim: Climate) -> dict:
    """Seasonal heat balance. Returns losses per path, gains, eta_gn, Q_H_nd (kWh)."""
    k = 24.0 * clim.hdd / 1000.0                      # W/K -> kWh/season
    q_el = {e.name: e.u * e.area * e.b * k for e in b.elements}
    a_env = sum(e.area for e in b.elements)
    q_tb = b.dU_tb * a_env * k
    volume = b.a_f * b.height
    h_v = RHO_C_AIR * b.n_air * volume
    q_v = h_v * k
    q_loss = sum(q_el.values()) + q_tb + q_v

    q_int = b.q_int * b.a_f * clim.hours / 1000.0
    q_sol = sum(e.area * e.g * FRAME_FACTOR * SHADING_FACTOR * clim.solar[e.orient]
                for e in b.elements if e.kind == "window")
    q_gain = q_int + q_sol

    h_tot = (sum(e.u * e.area * e.b for e in b.elements) + b.dU_tb * a_env + h_v)
    tau = b.c_m * b.a_f / (3600.0 * h_tot)            # time constant, h
    a = 1.0 + tau / 15.0                              # EN ISO 13790: a0=1, tau0=15 h
    gamma = q_gain / q_loss
    if abs(gamma - 1.0) < 1e-9:
        eta = a / (a + 1.0)
    else:
        eta = (1 - gamma ** a) / (1 - gamma ** (a + 1))
    q_nd = max(0.0, q_loss - eta * q_gain)
    return dict(q_el=q_el, q_tb=q_tb, q_v=q_v, q_loss=q_loss, q_int=q_int, q_sol=q_sol,
                q_gain=q_gain, gamma=gamma, eta_gn=eta, tau=tau, h_tot=h_tot, q_nd=q_nd)


# --------------------------------------------------------------------------
# 4. Delivered energy, EPC, primary energy, CO2
# --------------------------------------------------------------------------
def epc_class(ep: float, floors: int) -> str:
    th = EPC_THRESHOLDS["1-3" if floors <= 3 else "4+"]
    for i, t in enumerate(th[:-1]):
        if ep < t:
            return CLASSES[i]
    return "F" if ep <= th[-1] else "G"


def appliance_energy(a: Appliance) -> tuple[float, float]:
    """Annual (active, standby) energy in kWh."""
    if a.continuous:
        return a.p_active * 24.0 * 365.0 / 1000.0, 0.0
    h_sb = (24.0 - a.h_active) if a.h_standby is None else a.h_standby
    return (a.p_active * a.h_active * 365.0 / 1000.0,
            a.p_standby * h_sb * 365.0 / 1000.0)


def compute_case(case: Case, clim: Climate) -> dict:
    b, hs, dw = case.building, case.heating, case.dhw
    hb = heat_balance(b, clim)

    # --- heating chain (Order 169, section V): from need towards the source
    q_gen_out = hb["q_nd"] / (hs.eta_em * hs.eta_dis)
    e_h = q_gen_out / hs.eta_gen
    # --- DHW chain (Order 169, section VII, eq. 28-29)
    v_w = dw.liters_pp_day * b.occupants * 365.0                        # kg/year
    q_dhw_nd = C_WATER * v_w * (dw.t_del - dw.t_cold) / 3600.0         # kWh/year
    q_dhw_out = q_dhw_nd * (1.0 + dw.loss_frac + dw.draw_off_loss)
    e_dhw = q_dhw_out / dw.eta_gen

    # --- non-regulated end uses (user inventory)
    e_light = sum(l.n * l.watts * l.h_day * 365.0 / 1000.0 for l in case.lamps)
    e_act = e_sb = 0.0
    for a in case.appliances:
        ea, es = appliance_energy(a)
        e_act += ea
        e_sb += es
    e_cook = case.cooking_kwh_pp * b.occupants

    rows = [
        ("Space heating",      hs.carrier,       e_h),
        ("Hot water",          dw.carrier,       e_dhw),
        ("Cooking",            case.cooking_carrier, e_cook),
        ("Heating auxiliaries", "electricity",   hs.aux_kwh),
        ("Lighting",           "electricity",    e_light),
        ("Appliances (active)", "electricity",   e_act),
        ("Standby loads",      "electricity",    e_sb),
    ]
    df = pd.DataFrame(rows, columns=["end_use", "carrier", "delivered_kwh"])
    df["primary_kwh"] = df.apply(lambda r: r.delivered_kwh * CARRIERS[r.carrier]["f_p"], axis=1)
    df["co2_kg"] = df.apply(lambda r: r.delivered_kwh * CARRIERS[r.carrier]["k_co2"] / 1000.0, axis=1)

    # EPC indicator: heating + cooling + DHW delivered energy per m2 (Order 169, eq. 51)
    ep = (e_h + 0.0 + e_dhw) / b.a_f
    building_services = ["Space heating", "Hot water", "Heating auxiliaries", "Lighting"]
    mask = df.end_use.isin(building_services)
    return dict(
        hb=hb, table=df, ep=ep, epc=epc_class(ep, b.floors),
        ep_h=e_h / b.a_f, ep_dhw=e_dhw / b.a_f, q_nd_spec=hb["q_nd"] / b.a_f,
        q_gen_out=q_gen_out, e_h=e_h, e_dhw=e_dhw, q_dhw_nd=q_dhw_nd, q_dhw_out=q_dhw_out,
        e_p_building=df[mask].primary_kwh.sum() / b.a_f,
        co2_building=df[mask].co2_kg.sum() / b.a_f,
        e_total=df.delivered_kwh.sum(), p_total=df.primary_kwh.sum(), co2_total=df.co2_kg.sum(),
    )


def by_carrier(res: dict) -> pd.Series:
    return res["table"].groupby("carrier").delivered_kwh.sum()


# --------------------------------------------------------------------------
# 5. Standby analysis
# --------------------------------------------------------------------------
def standby_report(appliances: list, threshold_w: float = 1.0) -> pd.DataFrame:
    """Inventory-based standby analysis. A device is flagged as parasitic when
    its standby power exceeds `threshold_w` (cf. Ecodesign limits 0.5-2 W)."""
    rows = []
    for a in appliances:
        if a.continuous:
            continue
        _, es = appliance_energy(a)
        rows.append(dict(device=a.name, p_standby_w=a.p_standby,
                         kwh_year=es, flagged=a.p_standby > threshold_w,
                         switchable=a.switchable,
                         avoidable_kwh=es if a.switchable else 0.0))
    df = pd.DataFrame(rows).sort_values("kwh_year", ascending=False).reset_index(drop=True)
    df["share_pct"] = 100.0 * df.kwh_year / df.kwh_year.sum()
    df["cum_share_pct"] = df.share_pct.cumsum()
    return df


def simulate_load_profile(appliances: list, days: int = 14, seed: int = 42,
                          start: str = "2026-02-02") -> tuple[pd.Series, float, float]:
    """Synthetic 1-min household load profile aggregated to 15-min means.
    Returns (series in W, true night-mean load in W, true non-cycling floor
    load in W). Replace with real smart-meter data when available."""
    rng = np.random.default_rng(seed)
    n = days * 1440
    idx = pd.date_range(start, periods=n, freq="1min")
    p = np.zeros(n)
    truth = floor = 0.0
    for a in appliances:
        is_fridge = a.continuous and a.name.lower().startswith("refrigerator")
        truth += a.p_active if a.continuous else a.p_standby
        floor += 0.0 if is_fridge else (a.p_active if a.continuous else a.p_standby)
        for d in range(days):
            if is_fridge:
                # compressor cycling: 30 % duty, 40-min period, random phase per day
                period, duty = 40, 0.30
                on = ((np.arange(1440) + rng.integers(0, period)) % period) < duty * period
                seg = np.where(on, a.p_active / duty, 0.0)
            elif a.continuous:
                seg = np.full(1440, a.p_active, dtype=float)
            else:
                seg = np.full(1440, a.p_standby, dtype=float)
                if a.h_active > 0:      # one evening session, random start 17:00-23:00
                    dur = int(a.h_active * 60 * rng.uniform(0.8, 1.2))
                    s0 = int(rng.integers(17 * 60, max(17 * 60 + 1, 23 * 60 - dur)))
                    seg[s0:s0 + dur] = a.p_active
            p[d * 1440:(d + 1) * 1440] += seg
    p += rng.normal(0, 1.5, n).clip(-3, 3)            # meter noise
    s = pd.Series(p.clip(min=0), index=idx).resample("15min").mean()
    return s, float(truth), float(floor)


def estimate_baseload(load: pd.Series, night=(1, 5), q: float = 0.10) -> float:
    """Night-time baseload estimator: per-night q-quantile of 15-min power
    between `night[0]` and `night[1]` o'clock, median over all nights.
    A low quantile (q=0.10) returns the non-cycling floor load; q=0.5 returns
    the typical night-time mean including cycling devices (refrigerator)."""
    m = (load.index.hour >= night[0]) & (load.index.hour < night[1])
    nights = load[m]
    per_night = nights.groupby(nights.index.date).quantile(q)
    return float(per_night.median())


# --------------------------------------------------------------------------
# 6. Sankey flow builder
# --------------------------------------------------------------------------
def build_flows(res: dict, case: Case) -> list[tuple[str, str, float]]:
    """Return links (source, target, kWh/year). Columns: carriers -> end uses
    -> useful energy / loss paths. Net heating need is allocated to envelope
    paths proportionally to their share in Q_loss (documented simplification)."""
    hb, hs, dw, t = res["hb"], case.heating, case.dhw, res["table"]
    car = lambda eu: t.loc[t.end_use == eu, "carrier"].iloc[0]
    val = lambda eu: float(t.loc[t.end_use == eu, "delivered_kwh"].iloc[0])
    names = {"gas": "Natural gas", "electricity": "Electricity", "ambient": "Ambient heat"}
    L: list[tuple[str, str, float]] = []

    # heating: generator output vs delivered energy (heat pump -> ambient input)
    e_h, q_out, q_nd = val("Space heating"), res["q_gen_out"], hb["q_nd"]
    if hs.eta_gen > 1.0:
        L.append((names["ambient"], "Space heating", q_out - e_h))
        sys_loss = q_out - q_nd
    else:
        sys_loss = (e_h - q_out) + (q_out - q_nd)
    L.append((names[car("Space heating")], "Space heating", e_h))
    paths = {}
    for e in case.building.elements:
        key = {"wall": "Walls", "roof": "Roof", "floor": "Floor",
               "window": "Windows & doors", "door": "Windows & doors"}[e.kind]
        paths[key] = paths.get(key, 0.0) + hb["q_el"][e.name]
    paths["Thermal bridges"] = hb["q_tb"]
    paths["Ventilation"] = hb["q_v"]
    for k, v in paths.items():
        L.append(("Space heating", f"Loss: {k}", q_nd * v / hb["q_loss"]))
    L.append(("Space heating", "Loss: heating system", sys_loss))

    # DHW
    e_w, q_out_w, q_nd_w = val("Hot water"), res["q_dhw_out"], res["q_dhw_nd"]
    if dw.eta_gen > 1.0:
        L.append((names["ambient"], "Hot water", q_out_w - e_w))
        gen_loss = 0.0
    else:
        gen_loss = e_w - q_out_w
    L.append((names[car("Hot water")], "Hot water", e_w))
    L.append(("Hot water", "Useful hot water", q_nd_w))
    L.append(("Hot water", "Loss: DHW system", (q_out_w - q_nd_w) + gen_loss))

    # other end uses
    for eu, tgt in [("Cooking", "Useful cooking"), ("Lighting", "Useful light & appliances"),
                    ("Appliances (active)", "Useful light & appliances"),
                    ("Heating auxiliaries", "Auxiliary electricity"),
                    ("Standby loads", "Standby (parasitic)")]:
        v = val(eu)
        L.append((names[car(eu)], eu, v))
        L.append((eu, tgt, v))
    return [l for l in L if l[2] > 1e-6]


def check_conservation(links: list, tol: float = 1e-6) -> bool:
    """Every intermediate node must satisfy inflow == outflow."""
    inflow, outflow = {}, {}
    for s, t, v in links:
        outflow[s] = outflow.get(s, 0.0) + v
        inflow[t] = inflow.get(t, 0.0) + v
    mid = set(inflow) & set(outflow)
    return all(abs(inflow[n] - outflow[n]) < tol for n in mid)


# --------------------------------------------------------------------------
# 7. Techno-economic module
# --------------------------------------------------------------------------
@dataclass
class Economics:
    discount: float = 0.08        # ASSUMPTION: nominal discount rate
    escalation: float = 0.03      # ASSUMPTION: annual energy-price growth


@dataclass
class Measure:
    name: str
    apply: Callable[[Case], Case]
    capex: float                  # UAH (ASSUMPTION: indicative market prices)
    life: int                     # years


def apply_measures(case: Case, measures: list[Measure]) -> Case:
    c = deepcopy(case)
    for m in measures:
        c = m.apply(c)
    return c


def evaluate(case: Case, measures: list[Measure], clim: Climate, eco: Economics,
             label: Optional[str] = None) -> dict:
    """Evaluate a measure or a package of measures against the base case."""
    r0 = compute_case(case, clim)
    r1 = compute_case(apply_measures(case, measures), clim)
    c0, c1 = by_carrier(r0), by_carrier(r1)
    saving_uah = sum((c0.get(k, 0.0) - c1.get(k, 0.0)) * CARRIERS[k]["price"] for k in CARRIERS)
    capex = sum(m.capex for m in measures)
    life = int(round(sum(m.capex * m.life for m in measures) / capex))   # capex-weighted
    npv = -capex + sum(saving_uah * (1 + eco.escalation) ** (t - 1) / (1 + eco.discount) ** t
                       for t in range(1, life + 1))
    co2 = (r0["table"].co2_kg.sum() - r1["table"].co2_kg.sum()) / 1000.0   # t/year
    return dict(measure=label or " + ".join(m.name for m in measures),
                capex_uah=capex, life_yr=life, saving_uah_yr=saving_uah,
                spp_yr=capex / saving_uah if saving_uah > 0 else np.inf,
                npv_uah=npv, roi_pct=100.0 * npv / capex,
                d_ep=r0["ep"] - r1["ep"], ep_after=r1["ep"], epc_after=r1["epc"],
                d_e_kwh=r0["e_total"] - r1["e_total"], co2_t_yr=co2)


# --------------------------------------------------------------------------
# 8. One-at-a-time sensitivity
# --------------------------------------------------------------------------
def sensitivity(case: Case, clim: Climate, rel: float = 0.20) -> pd.DataFrame:
    """Change in EP when each input is varied by +/- rel (indoor T by +/- 2 K)."""
    def scale_kind(kind, f):
        def fn(c: Case, _cl: Climate):
            for e in c.building.elements:
                if e.kind in kind:
                    e.u *= f
        return fn
    def scale_attr(obj, attr, f):
        def fn(c: Case, cl: Climate):
            tgt = {"b": c.building, "h": c.heating, "d": c.dhw, "cl": cl}[obj]
            setattr(tgt, attr, getattr(tgt, attr) * f)
        return fn
    params = {
        "U-value of walls":      lambda f: scale_kind(("wall",), f),
        "U-value of roof":       lambda f: scale_kind(("roof",), f),
        "U-value of floor":      lambda f: scale_kind(("floor",), f),
        "U-value of windows":    lambda f: scale_kind(("window", "door"), f),
        "Air change rate":       lambda f: scale_attr("b", "n_air", f),
        "Boiler efficiency":     lambda f: scale_attr("h", "eta_gen", f),
        "Emission/control eff.": lambda f: scale_attr("h", "eta_em", f),
        "Heating season length (±20 %)":lambda f: scale_attr("cl", "season_days", f),
        "Internal gains":        lambda f: scale_attr("b", "q_int", f),
        "Hot-water demand":      lambda f: scale_attr("d", "liters_pp_day", f),
    }
    base = compute_case(case, clim)["ep"]
    rows = []
    for name, mk in params.items():
        vals = []
        for f in (1 - rel, 1 + rel):
            c, cl = deepcopy(case), deepcopy(clim)
            mk(f)(c, cl)
            vals.append(compute_case(c, cl)["ep"] - base)
        rows.append(dict(parameter=name, d_low=vals[0], d_high=vals[1],
                         swing=abs(vals[1] - vals[0])))
    # indoor temperature +/- 2 K
    vals = []
    for dt in (-2.0, 2.0):
        cl = deepcopy(clim)
        cl.t_int += dt
        vals.append(compute_case(case, cl)["ep"] - base)
    rows.append(dict(parameter="Indoor set-point (±2 K)", d_low=vals[0], d_high=vals[1],
                     swing=abs(vals[1] - vals[0])))
    return pd.DataFrame(rows).sort_values("swing", ascending=False).reset_index(drop=True)
