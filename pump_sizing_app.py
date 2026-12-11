"""
Pump Sizing Tool – HYSYS-style hydraulic calculation sheet (Streamlit)
=====================================================================
Source -> suction line -> pump -> discharge line (instruments, equipment,
control valve) -> sink, with elevations and a full pressure balance.

Run (Windows Command Prompt):
    py -m pip install streamlit pandas numpy matplotlib
    py -m streamlit run pump_sizing_app.py
"""
import json
import math
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import Rectangle

st.set_page_config(page_title="Pump Sizing Tool", page_icon="💧", layout="wide")

# ============================================================ Step 1: constants & defaults
G, P_ATM = 9.81, 1.01325
P_UNITS = {"bar(a)": (1, 0), "bar(g)": (1, P_ATM), "kPa(a)": (0.01, 0), "kPa(g)": (0.01, P_ATM),
           "psi(a)": (0.0689476, 0), "psi(g)": (0.0689476, P_ATM), "MPa(a)": (10, 0)}
MOTORS_KW = [0.37, 0.55, 0.75, 1.1, 1.5, 2.2, 3, 4, 5.5, 7.5, 11, 15, 18.5, 22, 30, 37, 45, 55, 75, 90,
             110, 132, 160, 200, 250, 315, 355, 400, 450, 500, 560, 630, 710, 800, 900, 1000, 1250, 1500]
SEG_TYPES = ["Pipe", "Fittings (K)", "Instrument", "Equipment", "Strainer/Filter", "Manual valve"]
END_TYPES = ["Pressurized vessel", "Atmospheric tank", "Header / pipeline"]
COLS = ["Item", "Type", "Length [m]", "ID [mm]", "K [-]", "Fixed ΔP @ rated [bar]"]

DEF = dict(
    tag="P-101 A/B", service="Separator liquid to stabiliser", p_unit="bar(a)",
    mass=120000.0, rho=750.0, mu=0.8, pv=7.0, temp=45.0,
    src_type="Pressurized vessel", src_p=7.0, src_pmax=10.0, z_lll=4.0, z_hll=6.0, z_pump=0.5,
    snk_type="Pressurized vessel", snk_p=14.0, z_snk=18.0,
    margin=110.0, rough=0.045, cv_min=0.7, cv_pct=30.0, eta_mode="Estimate", eta_in=70.0,
    npshr=0.0, npsh_margin=1.0, so_ratio=1.20, vel_suc=1.5, vel_dis=3.0)

SUC_DEFAULT = pd.DataFrame([
    ["Suction line 8\" Sch 40", "Pipe", 25.0, 202.7, 0.0, 0.0],
    ["Entrance + 4×90° elbows + gate valve", "Fittings (K)", 0.0, 202.7, 2.29, 0.0],
    ["Temporary strainer", "Strainer/Filter", 0.0, 0.0, 0.0, 0.07]], columns=COLS)
DIS_DEFAULT = pd.DataFrame([
    ["Discharge line 6\" Sch 40", "Pipe", 150.0, 154.1, 0.0, 0.0],
    ["10×90° elbows + check + 2 gate valves", "Fittings (K)", 0.0, 154.1, 6.24, 0.0],
    ["FE-101 orifice flowmeter", "Instrument", 0.0, 0.0, 0.0, 0.25],
    ["E-101 exchanger (tube side)", "Equipment", 0.0, 0.0, 0.0, 0.70],
    ["Line to V-102, 6\" Sch 40", "Pipe", 60.0, 154.1, 0.0, 0.0]], columns=COLS)

for k, v in DEF.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("suc_df", SUC_DEFAULT)
st.session_state.setdefault("dis_df", DIS_DEFAULT)
st.session_state.setdefault("pumps", [])


def to_bara(v, unit):
    f, o = P_UNITS[unit]
    return v * f + o


def from_bara(v, unit):
    f, o = P_UNITS[unit]
    return (v - o) / f


# ============================================================ Step 2: HYSYS stream import
def parse_hysys(text):
    """Read 'Property [unit] <tab> value' lines copied from a HYSYS worksheet."""
    out = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = re.split(r"\t|:", line, maxsplit=1)
        label = parts[0].lower()
        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?",
                          parts[1] if len(parts) > 1 else line)
        if not nums:
            continue
        val = float((nums[0] if len(parts) > 1 else nums[-1]).replace(",", ""))
        if ("vap" in label and "press" in label) or "true vp" in label:
            key = "pv"
        elif "press" in label:
            key = "p"
        elif "temp" in label:
            key = "temp"
        elif "mass flow" in label:
            key = "mass"
        elif "density" in label and "std" not in label and "molar" not in label:
            key = "rho"
        elif "visc" in label and "kin" not in label:
            key = "mu"
        else:
            continue
        if key in out:
            continue
        if key in ("p", "pv"):
            if "psi" in label:
                val *= 0.0689476
            elif "mpa" in label:
                val *= 10
            elif "bar" in label:
                pass
            else:
                val /= 100                                   # HYSYS default kPa
            if "(g)" in label or "barg" in label or "psig" in label or "kpag" in label:
                val += P_ATM
        elif key == "mass":
            if "lb" in label:
                val *= 0.45359237
            elif "kg/s" in label:
                val *= 3600
            elif "tonne" in label or "t/h" in label:
                val *= 1000
        elif key == "rho" and "lb" in label:
            val *= 16.0185
        out[key] = val
    return out


def cb_import():
    vals = parse_hysys(st.session_state.get("hysys_text", ""))
    if not vals:
        st.session_state["import_msg"] = "⚠ No recognised properties found."
        return
    u = st.session_state["p_unit"]
    for k in ("mass", "rho", "mu", "temp"):
        if k in vals:
            st.session_state[k] = float(vals[k])
    if "p" in vals:
        st.session_state["src_p"] = float(from_bara(vals["p"], u))
    if "pv" in vals:
        st.session_state["pv"] = float(from_bara(vals["pv"], u))
    names = {"mass": "mass flow", "rho": "density", "mu": "viscosity", "temp": "temperature",
             "p": "pressure → source pressure", "pv": "vapour pressure"}
    st.session_state["import_msg"] = "✓ Imported: " + ", ".join(names[k] for k in vals)


def cb_load_case():
    f = st.session_state.get("case_file")
    if f is None:
        return
    data = json.load(f)
    for k, v in data.get("inputs", {}).items():
        if k in DEF:
            st.session_state[k] = v
    for t in ("suc", "dis"):
        if t in data:
            st.session_state[f"{t}_df"] = pd.DataFrame(data[t], columns=COLS)
            st.session_state.pop(f"{t}_ed", None)


def cb_add_pump(summary):
    st.session_state["pumps"] = [p for p in st.session_state["pumps"] if p["Tag"] != summary["Tag"]]
    st.session_state["pumps"].append(summary)


# ============================================================ Step 3: hydraulics
def friction_factor(re_, d, rough):
    if re_ <= 0:
        return 0.0
    if re_ < 2300:
        return 64 / re_
    return 0.25 / math.log10(rough / (3.7 * d) + 5.74 / re_ ** 0.9) ** 2


def line_losses(df, q_m3h, rho, mu_cp, rough_mm):
    rows = []
    for r in df.fillna(0).to_dict("records"):
        L, idm = float(r["Length [m]"] or 0), float(r["ID [mm]"] or 0)
        K, fix = float(r["K [-]"] or 0), float(r["Fixed ΔP @ rated [bar]"] or 0)
        v = re_ = dpv = 0.0
        if idm > 0 and q_m3h > 0:
            d = idm / 1000
            v = q_m3h / 3600 / (math.pi * d * d / 4)
            re_ = rho * v * d / (mu_cp * 1e-3)
            dpv = (friction_factor(re_, d, rough_mm / 1000) * L / d + K) * rho * v * v / 2 / 1e5
        rows.append({"Item": str(r["Item"] or ""), "Type": str(r["Type"] or "Pipe"),
                     "Velocity [m/s]": v, "Re": re_, "ΔP [bar]": dpv + fix})
    res = pd.DataFrame(rows, columns=["Item", "Type", "Velocity [m/s]", "Re", "ΔP [bar]"])
    return res, float(res["ΔP [bar]"].sum()) if len(res) else 0.0


def calculate(s, suc, dis):
    rho, mu, u = s["rho"], s["mu"], s["p_unit"]
    rg = rho * G / 1e5                                           # bar per metre of liquid
    q_n = s["mass"] / rho
    q_r = q_n * s["margin"] / 100
    atm_src, atm_snk = s["src_type"] == "Atmospheric tank", s["snk_type"] == "Atmospheric tank"
    src_p = P_ATM if atm_src else to_bara(s["src_p"], u)
    src_pmax = P_ATM if atm_src else to_bara(s["src_pmax"], u)
    snk_p = P_ATM if atm_snk else to_bara(s["snk_p"], u)
    pv = to_bara(s["pv"], u)
    suc_t, dp_suc = line_losses(suc, q_r, rho, mu, s["rough"])
    dis_t, dp_dis = line_losses(dis, q_r, rho, mu, s["rough"])
    st_suc = rg * (s["z_lll"] - s["z_pump"])
    st_dis = rg * (s["z_snk"] - s["z_pump"])
    ps = src_p + st_suc - dp_suc
    npsha = (ps - pv) / rg
    dp_cv = max(s["cv_min"], s["cv_pct"] / 100 * (dp_suc + dp_dis))
    pdis = snk_p + st_dis + dp_dis + dp_cv
    dpp = pdis - ps
    head = dpp / rg
    if s["eta_mode"] == "Estimate":
        eta = min(max(0.88 - 0.9 / max(q_r, 0.1) ** 0.35, 0.30), 0.85)
    else:
        eta = s["eta_in"] / 100
    hyd = q_r / 3600 * dpp * 1e5 / 1000
    brake = hyd / eta
    factor = 1.25 if brake < 22 else (1.15 if brake <= 55 else 1.10)       # API 610 driver margin
    motor = next((m for m in MOTORS_KW if m >= brake * factor), None)
    h_so = s["so_ratio"] * head
    ps_max = src_pmax + rg * (s["z_hll"] - s["z_pump"])
    p_so = ps_max + h_so * rg
    kv = q_r * math.sqrt((rho / 1000) / dp_cv)
    return dict(rho=rho, rg=rg, q_n=q_n, q_r=q_r, src_p=src_p, snk_p=snk_p, pv=pv, suc_t=suc_t,
                dis_t=dis_t, dp_suc=dp_suc, dp_dis=dp_dis, st_suc=st_suc, st_dis=st_dis, ps=ps,
                npsha=npsha, dp_cv=dp_cv, pdis=pdis, dpp=dpp, head=head, eta=eta, hyd=hyd,
                brake=brake, factor=factor, motor=motor, h_so=h_so, ps_max=ps_max, p_so=p_so, kv=kv)


# ============================================================ Step 4: schematic (elevation view)
MARK = {"Instrument": ("o", "white", "k"), "Equipment": ("s", "#d5dbdb", "k"),
        "Strainer/Filter": ("D", "#d5dbdb", "k"), "Manual valve": (r"$\bowtie$", "k", "k"),
        "CV": (r"$\bowtie$", "#c0392b", "#c0392b")}


def draw_schematic(R, s, suc, dis):
    zp, zl, zh, zs = s["z_pump"], s["z_lll"], s["z_hll"], s["z_snk"]
    xs, xp, xk = 1.0, 4.2, 12.2
    blue = "#1e5aa8"
    lows = [0, zp, zl, zs, min(zl, zh) - 1.5, zs - 2.0]
    highs = [zp, zh, zl, zs + 1.5, max(zl, zh) + 1.5]
    ymin, ymax = min(lows) - 2.5, max(highs) + 2.5
    off = 0.07 * (ymax - ymin)
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.axhline(0, color="#8d6e63", lw=2)
    ax.text(0.0, 0.15 * off, "Grade EL 0.0", fontsize=7, color="#8d6e63")

    # source
    if s["src_type"] == "Header / pipeline":
        ax.plot([xs - 0.8, xs + 0.6], [zl, zl], color="#555", lw=7, solid_capstyle="butt")
        ax.text(xs - 0.1, zl + off, "Source header", ha="center", fontsize=9, fontweight="bold")
        path = [(xs + 0.6, zl), (xs + 1.2, zl), (xs + 1.2, zp), (xp, zp)]
    else:
        bot, top = min(zl, zh) - 1.5, max(zl, zh) + 1.5
        ax.add_patch(Rectangle((xs - 0.7, bot), 1.4, zl - bot, fc="#aed6f1", ec="none"))
        ax.add_patch(Rectangle((xs - 0.7, bot), 1.4, top - bot, fc="none", ec="k", lw=1.5))
        ax.plot([xs - 0.7, xs + 0.7], [zh, zh], "--", color=blue, lw=1)
        ax.text(xs + 0.78, zh, f"HLL {zh:g} m", fontsize=7, va="center")
        ax.text(xs + 0.78, zl, f"LLL {zl:g} m", fontsize=7, va="center")
        ax.text(xs, top + 0.4 * off, s["src_type"], ha="center", fontsize=9, fontweight="bold")
        path = [(xs, bot), (xs, zp), (xp, zp)]
    ax.text(xs, ymax - 0.6 * off, f"P = {R['src_p']:.2f} bara", ha="center", fontsize=9, color=blue)
    ax.plot(*zip(*path), color=blue, lw=2)

    # suction inline items
    items = [r for r in suc.fillna(0).to_dict("records") if r["Type"] in MARK]
    xs_items = np.linspace(path[-2][0] + 0.6, xp - 0.7, len(items)) if items else []
    dps = dict(zip(R["suc_t"]["Item"], R["suc_t"]["ΔP [bar]"]))
    for x, r in zip(xs_items, items):
        self_draw(ax, x, zp, r["Type"], str(r["Item"]), dps.get(str(r["Item"]), 0), off)

    # pump
    ax.plot(xp, zp, "o", ms=30, mfc="#f5b041", mec="k", zorder=5)
    ax.text(xp, zp, "P", ha="center", va="center", fontweight="bold", zorder=6)
    ax.text(xp, zp - 1.4 * off, f"{s['tag']}\nCL EL {zp:g} m", ha="center", va="top", fontsize=8)
    ax.text(xp - 0.45, zp + 0.9 * off, f"Ps {R['ps']:.2f}", ha="right", fontsize=8, color=blue)
    ax.text(xp + 0.45, zp + 0.9 * off, f"Pd {R['pdis']:.2f}", ha="left", fontsize=8, color="#c0392b")

    # discharge route
    xr = xk - 1.2
    if s["snk_type"] == "Header / pipeline":
        end = (xk - 0.6, zs)
        ax.plot([xk - 0.6, xk + 0.8], [zs, zs], color="#555", lw=7, solid_capstyle="butt")
        ax.text(xk + 0.1, zs + off, "Sink header", ha="center", fontsize=9, fontweight="bold")
    else:
        end = (xk - 0.7, zs)
        ax.add_patch(Rectangle((xk - 0.7, zs - 2.0), 1.4, 3.5, fc="none", ec="k", lw=1.5))
        ax.text(xk, zs + 1.5 + 0.4 * off, s["snk_type"], ha="center", fontsize=9, fontweight="bold")
    ax.plot([xp, xr, xr, end[0]], [zp, zp, zs, zs], color="#c0392b", lw=2)
    ax.text(xk, ymax - 0.6 * off, f"P = {R['snk_p']:.2f} bara", ha="center", fontsize=9, color="#c0392b")
    ax.text(xr + 0.1, zs - 0.5 * off, f"EL {zs:g} m", fontsize=7)

    items = [r for r in dis.fillna(0).to_dict("records") if r["Type"] in MARK]
    items.append({"Type": "CV", "Item": "Control valve"})
    dps = dict(zip(R["dis_t"]["Item"], R["dis_t"]["ΔP [bar]"]))
    dps["Control valve"] = R["dp_cv"]
    for x, r in zip(np.linspace(xp + 1.2, xr - 0.6, len(items)), items):
        self_draw(ax, x, zp, r["Type"], str(r["Item"]), dps.get(str(r["Item"]), 0), off)

    ax.set(xlim=(-0.3, 13.6), ylim=(ymin, ymax), ylabel="Elevation [m]", xticks=[])
    ax.grid(axis="y", alpha=0.3)
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig


def self_draw(ax, x, y, typ, name, dp, off):
    m, fc, ec = MARK[typ]
    ax.plot(x, y, marker=m, ms=16 if m.startswith("$") else 12, mfc=fc, mec=ec,
            color=fc, ls="", zorder=5)
    short = name if len(name) <= 16 else name[:15] + "…"
    ax.text(x, y - 0.9 * off, f"{short}\nΔP {dp:.2f} bar", ha="center", va="top", fontsize=6.5)


# ============================================================ Step 5: layout & inputs
st.title("💧 Pump Sizing Tool")
st.caption("HYSYS-style hydraulic calculation sheet · source → suction line → pump → discharge line → sink")
top = st.container()

sb = st.sidebar
sb.header("Pump & design basis")
sb.text_input("Pump tag", key="tag")
sb.text_input("Service", key="service")
sb.selectbox("Pressure unit for inputs", list(P_UNITS), key="p_unit")
sb.number_input("Rated / normal flow [%]", 100.0, 200.0, step=5.0, key="margin")
sb.number_input("Pipe roughness [mm]", 0.0, 5.0, step=0.005, format="%.3f", key="rough")
sb.subheader("Control valve")
sb.number_input("Minimum CV ΔP [bar]", 0.0, 20.0, step=0.1, key="cv_min")
sb.number_input("CV ΔP as % of line friction", 0.0, 200.0, step=5.0, key="cv_pct")
sb.subheader("Pump")
sb.radio("Efficiency", ["Estimate", "Vendor / input"], key="eta_mode", horizontal=True)
sb.number_input("Efficiency [%]", 10.0, 95.0, step=1.0, key="eta_in",
                disabled=st.session_state["eta_mode"] == "Estimate")
sb.number_input("NPSHr from vendor [m] (0 = unknown)", 0.0, 100.0, step=0.5, key="npshr")
sb.number_input("Required NPSH margin [m]", 0.0, 10.0, step=0.1, key="npsh_margin")
sb.number_input("Shut-off / rated head ratio", 1.0, 1.6, step=0.01, key="so_ratio")
sb.subheader("Velocity limits")
sb.number_input("Suction max [m/s]", 0.1, 10.0, step=0.1, key="vel_suc")
sb.number_input("Discharge max [m/s]", 0.1, 10.0, step=0.1, key="vel_dis")

t_str, t_end, t_suc, t_dis, t_res, t_list = st.tabs(
    ["1 · Stream data", "2 · Source & sink", "3 · Suction line", "4 · Discharge line",
     "5 · Results & datasheet", "6 · Pump list"])
u = st.session_state["p_unit"]

with t_str:
    with st.expander("📋 Import from HYSYS (paste worksheet rows)", expanded=False):
        st.caption("In HYSYS, open the pump suction stream → Worksheet → Conditions/Properties, "
                   "select the rows and copy (Ctrl+C), then paste here. Recognised: Pressure, "
                   "Temperature, Mass Flow, Mass Density, Viscosity, Vapour Pressure / True VP. "
                   "Units in brackets are read; kPa is assumed if none.")
        st.text_area("HYSYS data", key="hysys_text", height=140,
                     placeholder="Temperature [C]\t45.00\nPressure [kPa]\t700.0\nMass Flow [kg/h]\t120000\n"
                                 "Mass Density [kg/m3]\t750.0\nViscosity [cP]\t0.80\nVapour Pressure [kPa]\t700.0")
        st.button("Import stream data", on_click=cb_import)
        if st.session_state.get("import_msg"):
            st.info(st.session_state["import_msg"])
    c1, c2, c3 = st.columns(3)
    c1.number_input("Mass flow (normal) [kg/h]", 0.001, 1e8, step=1000.0, key="mass")
    c1.number_input("Temperature [°C] (info)", -100.0, 400.0, step=1.0, key="temp")
    c2.number_input("Liquid density [kg/m³]", 300.0, 2000.0, step=5.0, key="rho")
    c2.number_input("Viscosity [cP]", 0.01, 10000.0, step=0.1, key="mu")
    c3.number_input(f"Vapour pressure at pumping T [{u}]", -1.0, 1000.0, step=0.1, key="pv",
                    help="For liquid from a separator at bubble point, use the separator pressure.")

with t_end:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Source (suction side)**")
        st.selectbox("Source type", END_TYPES, key="src_type")
        atm = st.session_state["src_type"] == "Atmospheric tank"
        st.number_input(f"Operating pressure [{u}]", -1.0, 1000.0, step=0.1, key="src_p", disabled=atm)
        st.number_input(f"Maximum pressure, e.g. PSV set [{u}]", -1.0, 1000.0, step=0.1, key="src_pmax",
                        disabled=atm)
        st.number_input("Low liquid level LLL / tie-in elevation [m]", -100.0, 500.0, step=0.5, key="z_lll")
        st.number_input("High liquid level HLL [m]", -100.0, 500.0, step=0.5, key="z_hll")
    with c2:
        st.markdown("**Pump**")
        st.number_input("Pump centreline elevation [m]", -100.0, 500.0, step=0.1, key="z_pump")
        st.caption("Elevations are relative to grade. LLL is used for rated suction pressure and NPSHa; "
                   "HLL with maximum source pressure for shut-off pressure.")
    with c3:
        st.markdown("**Sink (discharge side)**")
        st.selectbox("Sink type", END_TYPES, key="snk_type")
        st.number_input(f"Operating pressure [{u}]", -1.0, 1000.0, step=0.1, key="snk_p",
                        disabled=st.session_state["snk_type"] == "Atmospheric tank")
        st.number_input("Discharge point elevation (inlet nozzle / max level) [m]", -100.0, 500.0,
                        step=0.5, key="z_snk")

col_cfg = {"Type": st.column_config.SelectboxColumn("Type", options=SEG_TYPES, required=True),
           "Item": st.column_config.TextColumn("Item", width="large")}
with t_suc:
    st.caption("One row per pipe segment, fittings group or inline item. Pipe/fittings losses use "
               "Darcy–Weisbach at rated flow; instruments/equipment use a fixed ΔP at rated flow.")
    suc = st.data_editor(st.session_state["suc_df"], num_rows="dynamic", column_config=col_cfg,
                         use_container_width=True, key="suc_ed")
with t_dis:
    st.caption("The control valve is added automatically from the rule in the sidebar.")
    dis = st.data_editor(st.session_state["dis_df"], num_rows="dynamic", column_config=col_cfg,
                         use_container_width=True, key="dis_ed")
    with st.expander("Typical K values (Crane, turbulent)"):
        st.table(pd.DataFrame({
            "Fitting": ["Pipe entrance (sharp)", "Pipe exit", "90° elbow std", "90° elbow LR",
                        "45° elbow", "Tee through run", "Tee through branch", "Gate valve open",
                        "Ball valve open", "Globe valve open", "Swing check valve", "Butterfly open"],
            "K (≈ 6–8\" line)": [0.5, 1.0, 0.45, 0.3, 0.24, 0.3, 0.9, 0.12, 0.05, 5.1, 1.5, 0.7]}))

# ============================================================ Step 6: calculate
s = {k: st.session_state[k] for k in DEF}
R = calculate(s, suc, dis)

checks = []
if R["head"] <= 0:
    checks.append(("info", "Source pressure alone can drive the flow: no pump needed for this case."))
if R["ps"] <= R["pv"]:
    checks.append(("error", "Suction pressure is below vapour pressure: the pump will cavitate."))
margin_req = s["npsh_margin"]
if s["npshr"] > 0:
    nm = R["npsha"] - s["npshr"]
    lvl = "success" if nm >= margin_req else "error"
    checks.append((lvl, f"NPSH margin = {nm:.2f} m (required ≥ {margin_req:g} m)."))
else:
    checks.append(("info", f"Specify pumps with NPSHr ≤ {R['npsha'] - margin_req:.2f} m "
                           f"(NPSHa {R['npsha']:.2f} m − margin {margin_req:g} m)."))
for name, tab, lim in (("Suction", R["suc_t"], s["vel_suc"]), ("Discharge", R["dis_t"], s["vel_dis"])):
    fast = tab[(tab["Type"] == "Pipe") & (tab["Velocity [m/s]"] > lim)]
    for _, r in fast.iterrows():
        checks.append(("warning", f"{name}: '{r['Item']}' velocity {r['Velocity [m/s]']:.2f} m/s > {lim:g} m/s."))
if s["mu"] > 20:
    checks.append(("warning", "Viscosity > 20 cP: apply Hydraulic Institute viscosity correction "
                              "to head and efficiency, or consider a PD pump."))
if R["q_r"] < 3 and R["head"] > 150:
    checks.append(("info", "Low flow / high head: consider a reciprocating or other PD pump."))
elif R["head"] > 250:
    checks.append(("info", "High head: a multistage centrifugal pump is likely required."))
if R["motor"] is None:
    checks.append(("warning", "Power above the motor list: specify driver separately."))

# ============================================================ Step 7: results
motor_txt = f"{R['motor']:g} kW" if R["motor"] else "> 1500 kW"
with top:
    st.pyplot(draw_schematic(R, s, suc, dis))
    k = st.columns(6)
    k[0].metric("Rated flow", f"{R['q_r']:.1f} m³/h", f"normal {R['q_n']:.1f}", delta_color="off")
    k[1].metric("Differential head", f"{R['head']:.1f} m", f"ΔP {R['dpp']:.2f} bar", delta_color="off")
    k[2].metric("NPSHa", f"{R['npsha']:.2f} m")
    k[3].metric("Brake power", f"{R['brake']:.1f} kW", f"η {R['eta'] * 100:.0f} %", delta_color="off")
    k[4].metric("Motor rating", motor_txt)
    k[5].metric("Max shut-off pressure", f"{R['p_so']:.1f} bara")

balance = [
    ("Suction", "Source pressure (operating)", R["src_p"], "bara"),
    ("Suction", "+ Static head (LLL − pump CL)", R["st_suc"], "bar"),
    ("Suction", "− Suction line losses", -R["dp_suc"], "bar"),
    ("Suction", "= Suction pressure (rated)", R["ps"], "bara"),
    ("Suction", "Vapour pressure", R["pv"], "bara"),
    ("Suction", "NPSH available", R["npsha"], "m"),
    ("Discharge", "Sink pressure", R["snk_p"], "bara"),
    ("Discharge", "+ Static head (sink − pump CL)", R["st_dis"], "bar"),
    ("Discharge", "+ Discharge line losses", R["dp_dis"], "bar"),
    ("Discharge", "+ Control valve ΔP", R["dp_cv"], "bar"),
    ("Discharge", "= Discharge pressure (rated)", R["pdis"], "bara"),
    ("Pump", "Differential pressure", R["dpp"], "bar"),
    ("Pump", "Differential head", R["head"], "m"),
    ("Pump", "Normal / rated flow", R["q_n"], "m³/h"),
    ("Pump", "Rated flow", R["q_r"], "m³/h"),
    ("Pump", "Efficiency", R["eta"] * 100, "%"),
    ("Pump", "Hydraulic power", R["hyd"], "kW"),
    ("Pump", "Brake power", R["brake"], "kW"),
    ("Pump", f"Motor (brake × {R['factor']:.2f}, API 610)", R["motor"] or float("nan"), "kW"),
    ("Pump", "Shut-off head (estimate)", R["h_so"], "m"),
    ("Pump", "Max suction pressure (max P, HLL)", R["ps_max"], "bara"),
    ("Pump", "Max discharge pressure at shut-off", R["p_so"], "bara"),
    ("Control valve", "Required Kv at rated flow", R["kv"], "m³/h/√bar"),
    ("Control valve", "Required Cv at rated flow", R["kv"] * 1.156, "USgpm/√psi"),
]
bal = pd.DataFrame(balance, columns=["Section", "Item", "Value", "Unit"])
bal["Value"] = bal["Value"].round(3)

with t_res:
    for lvl, msg in checks:
        getattr(st, lvl)(msg)
    c1, c2 = st.columns([1, 1.15])
    with c1:
        st.markdown("**Pressure balance / pump datasheet**")
        st.dataframe(bal, hide_index=True, use_container_width=True, height=600)
        st.download_button("⬇ Datasheet (CSV)", bal.to_csv(index=False).encode(),
                           f"{s['tag']}_datasheet.csv".replace("/", "-"), "text/csv")
    with c2:
        st.markdown("**System curve vs. typical pump curve**")
        q = np.linspace(0, 1.3 * R["q_r"], 60)
        x2 = (q / R["q_r"]) ** 2
        static = R["head"] - (R["dp_suc"] + R["dp_dis"] + R["dp_cv"]) / R["rg"]
        sys_open = static + (R["dp_suc"] + R["dp_dis"]) / R["rg"] * x2
        sys_cv = sys_open + R["dp_cv"] / R["rg"] * x2
        pump = R["h_so"] - (R["h_so"] - R["head"]) * x2
        fig, ax = plt.subplots(figsize=(7, 4.3))
        ax.plot(q, pump, color="#c0392b", lw=2, label="Pump (estimated curve)")
        ax.plot(q, sys_cv, color="#1e5aa8", lw=2, label="System incl. control valve")
        ax.plot(q, sys_open, "--", color="#1e5aa8", label="System, CV fully open (approx.)")
        ax.axhline(static, ls=":", color="gray", label="Static head")
        ax.plot(R["q_r"], R["head"], "ko", label="Rated point")
        ax.axvline(R["q_n"], ls=":", color="green", label="Normal flow")
        ax.set(xlabel="Flow [m³/h]", ylabel="Head [m]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        st.markdown("**Line loss details at rated flow**")
        st.dataframe(pd.concat([R["suc_t"].assign(Side="Suction"), R["dis_t"].assign(Side="Discharge")])
                     .round({"Velocity [m/s]": 2, "Re": 0, "ΔP [bar]": 4}),
                     hide_index=True, use_container_width=True)
    summary = {"Tag": s["tag"], "Service": s["service"], "Rated flow [m³/h]": round(R["q_r"], 1),
               "Head [m]": round(R["head"], 1), "Ps [bara]": round(R["ps"], 2),
               "Pd [bara]": round(R["pdis"], 2), "NPSHa [m]": round(R["npsha"], 2),
               "Brake [kW]": round(R["brake"], 1), "Motor [kW]": R["motor"],
               "Shut-off P [bara]": round(R["p_so"], 1)}
    st.button("➕ Add / update this pump in the pump list", on_click=cb_add_pump, args=(summary,))

with t_list:
    if st.session_state["pumps"]:
        plist = pd.DataFrame(st.session_state["pumps"])
        st.dataframe(plist, hide_index=True, use_container_width=True)
        st.download_button("⬇ Pump list (CSV)", plist.to_csv(index=False).encode(), "pump_list.csv", "text/csv")
        if st.button("Clear pump list"):
            st.session_state["pumps"] = []
            st.rerun()
    else:
        st.info("No pumps yet. Size a pump, then click 'Add / update this pump' on the Results tab. "
                "Save each pump as a case file (sidebar) to reload it later.")

# ============================================================ Step 8: save / load cases
sb.divider()
sb.subheader("💾 Case file")
case = {"inputs": s, "suc": suc.fillna(0).values.tolist(), "dis": dis.fillna(0).values.tolist()}
sb.download_button("Save case (.json)", json.dumps(case, indent=1),
                   f"{s['tag']}.json".replace("/", "-"), "application/json")
sb.file_uploader("Load case", type="json", key="case_file", on_change=cb_load_case)
sb.caption("Screening calculation. Confirm with vendor pump curves and detailed hydraulics.")
