"""
Process Engineer Toolbox – natural gas processing + everyday tools (Streamlit)

Run (Windows Command Prompt):
    py -m pip install streamlit pandas
    py -m streamlit run process_toolbox.py
"""
import math
from datetime import date, timedelta

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Process Engineer Toolbox", page_icon="🛠️", layout="wide")

# =============================================================== Reference data
R_U = 8.31446                  # kJ/kmol·K
P_ATM = 101325.0               # Pa
V_SM3, V_NM3, V_SCF = 23.645, 22.414, 836.6   # m³/kmol @15 °C, m³/kmol @0 °C, scf/kmol @60 °F
LB_MMSCF_TO_MG_SM3 = 16.0185

# unit: (factor, offset) so that  base = value * factor + offset
UNITS = {
    "Pressure": {"bar(a)": (1e5, 0), "bar(g)": (1e5, P_ATM), "kPa(a)": (1e3, 0), "kPa(g)": (1e3, P_ATM),
                 "MPa(a)": (1e6, 0), "psi(a)": (6894.757, 0), "psi(g)": (6894.757, P_ATM),
                 "kg/cm²(a)": (98066.5, 0), "kg/cm²(g)": (98066.5, P_ATM), "atm": (P_ATM, 0),
                 "Pa": (1, 0), "mbar": (100, 0), "mmHg": (133.322, 0), "inH₂O": (249.089, 0), "mH₂O": (9806.65, 0)},
    "Temperature": {"°C": (1, 273.15), "°F": (5 / 9, 459.67 * 5 / 9), "K": (1, 0), "°R": (5 / 9, 0)},
    "Length": {"m": (1, 0), "mm": (1e-3, 0), "cm": (1e-2, 0), "km": (1e3, 0), "in": (0.0254, 0),
               "ft": (0.3048, 0), "yd": (0.9144, 0), "mile": (1609.344, 0)},
    "Mass": {"kg": (1, 0), "g": (1e-3, 0), "tonne": (1e3, 0), "lb": (0.45359237, 0),
             "short ton": (907.18474, 0), "long ton": (1016.047, 0)},
    "Volume": {"m³": (1, 0), "L": (1e-3, 0), "bbl": (0.158987, 0), "US gal": (0.00378541, 0),
               "UK gal": (0.00454609, 0), "ft³": (0.0283168, 0)},
    "Liquid flow": {"m³/h": (1, 0), "m³/d": (1 / 24, 0), "L/s": (3.6, 0), "L/min": (0.06, 0),
                    "bbl/d (BPD)": (0.158987 / 24, 0), "US gpm": (0.227125, 0)},
    "Mass flow": {"kg/h": (1, 0), "kg/s": (3600, 0), "t/h": (1000, 0), "t/d": (1000 / 24, 0),
                  "lb/h": (0.45359237, 0), "MTPA (Mt/yr)": (1e9 / 8760, 0)},
    "Energy": {"kJ": (1e3, 0), "MJ": (1e6, 0), "GJ": (1e9, 0), "J": (1, 0), "kWh": (3.6e6, 0),
               "MWh": (3.6e9, 0), "BTU": (1055.056, 0), "MMBTU": (1.055056e9, 0),
               "therm": (1.055056e8, 0), "kcal": (4186.8, 0), "boe": (6.118e9, 0)},
    "Power": {"kW": (1e3, 0), "MW": (1e6, 0), "W": (1, 0), "hp": (745.7, 0), "BTU/h": (0.293071, 0),
              "MMBTU/h": (293071, 0), "kcal/h": (1.163, 0), "TR (refrig. ton)": (3516.85, 0)},
    "Density": {"kg/m³": (1, 0), "g/cm³": (1000, 0), "lb/ft³": (16.0185, 0), "lb/US gal": (119.826, 0)},
    "Dynamic viscosity": {"cP (mPa·s)": (1, 0), "Pa·s": (1000, 0), "P (poise)": (100, 0), "lb/ft·s": (1488.16, 0)},
    "Kinematic viscosity": {"cSt (mm²/s)": (1, 0), "m²/s": (1e6, 0), "St": (100, 0), "ft²/s": (92903.04, 0)},
    "Heating value (vol.)": {"MJ/Sm³": (1, 0), "kJ/Sm³": (1e-3, 0), "BTU/scf": (0.037259, 0),
                             "kcal/Sm³": (0.0041868, 0)},
}
GAS_FLOW = {"MMSCFD": 1e6 / V_SCF / 24, "MSCFD": 1e3 / V_SCF / 24, "scf/h": 1 / V_SCF,
            "MSm³/d": 1e6 / V_SM3 / 24, "Sm³/d": 1 / V_SM3 / 24, "Sm³/h": 1 / V_SM3,
            "Nm³/h": 1 / V_NM3, "Nm³/d": 1 / V_NM3 / 24, "kmol/h": 1, "lbmol/h": 0.45359237}

# name, MW, Tc [K], Pc [bar], HHV [kJ/mol], LHV [kJ/mol], default mol %
COMPONENTS = [
    ("Methane", 16.043, 190.56, 45.99, 890.6, 802.6, 85.0),
    ("Ethane", 30.070, 305.32, 48.72, 1560.7, 1428.6, 6.0),
    ("Propane", 44.097, 369.83, 42.48, 2219.2, 2043.1, 3.0),
    ("i-Butane", 58.123, 407.80, 36.40, 2868.2, 2648.6, 0.7),
    ("n-Butane", 58.123, 425.12, 37.96, 2877.4, 2657.3, 0.8),
    ("i-Pentane", 72.150, 460.40, 33.80, 3528.8, 3264.7, 0.3),
    ("n-Pentane", 72.150, 469.70, 33.70, 3535.8, 3272.0, 0.2),
    ("Hexanes+ (as nC6)", 86.177, 507.60, 30.25, 4194.8, 3886.8, 0.3),
    ("Nitrogen", 28.014, 126.20, 33.98, 0.0, 0.0, 1.5),
    ("Carbon dioxide", 44.010, 304.13, 73.77, 0.0, 0.0, 2.0),
    ("Hydrogen sulfide", 34.081, 373.10, 89.63, 562.0, 518.0, 0.2),
    ("Water", 18.015, 647.10, 220.64, 0.0, 0.0, 0.0),
]
NPS_ID = [(2, 52.5), (3, 77.9), (4, 102.3), (6, 154.1), (8, 202.7), (10, 254.5), (12, 303.2),
          (14, 333.4), (16, 381.0), (18, 428.7), (20, 477.8), (24, 574.6), (30, 742.9), (36, 889.0)]


# =============================================================== Shared correlations
def z_dak(ppr, tpr):
    """Dranchuk & Abou-Kassem Z-factor (Newton iteration)."""
    A = [0.3265, -1.0700, -0.5339, 0.01569, -0.05165, 0.5475, -0.7361, 0.1844, 0.1056, 0.6134, 0.7210]

    def f(z):
        r = 0.27 * ppr / (z * tpr)
        rhs = (1 + (A[0] + A[1] / tpr + A[2] / tpr ** 3 + A[3] / tpr ** 4 + A[4] / tpr ** 5) * r
               + (A[5] + A[6] / tpr + A[7] / tpr ** 2) * r ** 2
               - A[8] * (A[6] / tpr + A[7] / tpr ** 2) * r ** 5
               + A[9] * (1 + A[10] * r ** 2) * (r ** 2 / tpr ** 3) * math.exp(-A[10] * r ** 2))
        return z - rhs

    z = 1.0
    for _ in range(100):
        d = (f(z + 1e-6) - f(z - 1e-6)) / 2e-6
        if d == 0:
            break
        zn = min(max(z - f(z) / d, 0.05), 3.0)
        if abs(zn - z) < 1e-10:
            return zn
        z = zn
    return z


def water_content(t_c, p_bara):
    """Bukacek correlation, sweet gas, lb/MMscf."""
    pv = 10 ** (8.07131 - 1730.63 / (233.426 + t_c)) * 0.0193368      # psia (Antoine)
    b = 10 ** (-3083.87 / (459.6 + t_c * 1.8 + 32) + 6.69449)
    return 47484 * pv / (p_bara * 14.5038) + b


def dew_point(w_lb, p_bara):
    lo, hi = -60.0, 200.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if water_content(mid, p_bara) < w_lb:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def to_kmolh(value, unit, mw):
    if unit == "kg/h":
        return value / mw
    return value * GAS_FLOW[unit]


def fmt(x):
    return f"{x:,.6g}"


# =============================================================== Pages
def page_converter():
    st.header("🔄 Unit converter")
    cat = st.selectbox("Quantity", list(UNITS) + ["Gas flow (standard / molar / mass)", "Oil gravity (°API ↔ SG)"])
    if cat.startswith("Oil gravity"):
        c1, c2 = st.columns(2)
        api = c1.number_input("°API", value=35.0)
        sg = 141.5 / (api + 131.5)
        c1.metric("Specific gravity (60/60 °F)", f"{sg:.4f}")
        c1.metric("Density @ 15 °C", f"{sg * 999.0:.1f} kg/m³")
        sg2 = c2.number_input("Specific gravity", value=0.85, format="%.4f")
        c2.metric("°API", f"{141.5 / sg2 - 131.5:.2f}")
        return
    if cat.startswith("Gas flow"):
        mw = st.number_input("Gas molecular weight [kg/kmol] (for mass units)", 1.0, 200.0, 18.5)
        units = {k: (v, 0) for k, v in GAS_FLOW.items()}
        units["kg/h"] = (1 / mw, 0)
        units["t/d"] = (1000 / 24 / mw, 0)
        st.caption("Sm³ = 15 °C, 1.01325 bar · Nm³ = 0 °C, 1.01325 bar · scf = 60 °F, 14.696 psia · ideal gas")
    else:
        units = UNITS[cat]
    c1, c2 = st.columns(2)
    val = c1.number_input("Value", value=1.0, format="%g")
    frm = c2.selectbox("From unit", list(units))
    f0, o0 = units[frm]
    base = val * f0 + o0
    table = pd.DataFrame([(u, fmt((base - o) / f)) for u, (f, o) in units.items()], columns=["Unit", "Value"])
    st.dataframe(table, hide_index=True, use_container_width=True)


def page_gas_props():
    st.header("🧪 Natural gas properties from composition")
    left, right = st.columns([1.1, 1])
    with left:
        df = pd.DataFrame(COMPONENTS, columns=["Component", "MW", "Tc", "Pc", "HHV", "LHV", "mol %"])
        ed = st.data_editor(df[["Component", "mol %"]], hide_index=True, disabled=["Component"],
                            use_container_width=True, key="comp")
        total = ed["mol %"].sum()
        st.caption(f"Sum = {total:.3f} mol % (normalised automatically)")
    if total <= 0:
        st.error("Enter a composition.")
        return
    with right:
        p = st.number_input("Pressure [bara]", 1.0, 700.0, 70.0)
        t = st.number_input("Temperature [°C]", -100.0, 300.0, 30.0)
    y = ed["mol %"].to_numpy() / total
    mw = float((y * df["MW"]).sum())
    sg = mw / 28.9647
    tpc, ppc = float((y * df["Tc"]).sum()), float((y * df["Pc"]).sum())
    a, b = y[9] + y[10], y[10]                                  # CO2 + H2S, H2S
    eps = (120 * (a ** 0.9 - a ** 1.6) + 15 * (b ** 0.5 - b ** 4)) * 5 / 9   # Wichert-Aziz [K]
    tpc2 = tpc - eps
    ppc2 = ppc * tpc2 / (tpc + b * (1 - b) * eps)
    tk = t + 273.15
    z = z_dak(p / ppc2, tk / tpc2)
    rho = p * 1e5 * mw / (z * R_U * 1000 * tk)
    hhv = float((y * df["HHV"]).sum()) / V_SM3
    lhv = float((y * df["LHV"]).sum()) / V_SM3
    bg = z * tk * P_ATM / (p * 1e5 * 288.15)
    with right:
        m = st.columns(2)
        m[0].metric("Molecular weight", f"{mw:.3f} kg/kmol")
        m[1].metric("Specific gravity (air = 1)", f"{sg:.4f}")
        m[0].metric("Z-factor (DAK)", f"{z:.4f}")
        m[1].metric("Density @ P, T", f"{rho:.2f} kg/m³")
        m[0].metric("HHV (gross)", f"{hhv:.2f} MJ/Sm³", f"{hhv / 0.037259:.0f} BTU/scf", delta_color="off")
        m[1].metric("LHV (net)", f"{lhv:.2f} MJ/Sm³", f"{lhv / 0.037259:.0f} BTU/scf", delta_color="off")
        m[0].metric("Wobbe index", f"{hhv / math.sqrt(sg):.2f} MJ/Sm³")
        m[1].metric("Gas FVF Bg", f"{bg * 1000:.3f} m³/1000 Sm³")
        st.caption(f"Tpc = {tpc2:.1f} K, Ppc = {ppc2:.2f} bar (Wichert–Aziz corrected, ε = {eps:.2f} K). "
                   "Ideal-gas heating values at 15 °C reference.")
        if b * 1e6 > 4:
            st.warning(f"Sour gas: H₂S = {b * 1e6:,.0f} ppmv (typical sales spec ≤ 4 ppmv).")
        if y[9] > 0.02:
            st.warning(f"CO₂ = {y[9] * 100:.2f} mol % (typical sales spec 2–3 mol %).")


def page_water():
    st.header("💧 Water content & water dew point (Bukacek, sweet gas)")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Saturated water content")
        t = st.number_input("Temperature [°C]", -40.0, 200.0, 40.0)
        p = st.number_input("Pressure [bara]", 1.0, 700.0, 70.0)
        w = water_content(t, p)
        st.metric("Water content", f"{w:.2f} lb/MMscf")
        st.metric("Water content", f"{w * LB_MMSCF_TO_MG_SM3:,.0f} mg/Sm³")
    with c2:
        st.subheader("Water dew point")
        unit = st.radio("Specification unit", ["lb/MMscf", "mg/Sm³"], horizontal=True)
        default = 7.0 if unit == "lb/MMscf" else 112.0
        spec = st.number_input(f"Water content [{unit}]", 0.01, 1e6, default)
        p2 = st.number_input("At pressure [bara]", 1.0, 700.0, 70.0, key="p2")
        w2 = spec if unit == "lb/MMscf" else spec / LB_MMSCF_TO_MG_SM3
        st.metric("Water dew point", f"{dew_point(w2, p2):.1f} °C")
        st.caption("Typical pipeline spec: 7 lb/MMscf (≈ 112 mg/Sm³). Below 0 °C the result is a "
                   "metastable-liquid estimate.")
    temps = list(range(-10, 101, 5))
    curve = pd.DataFrame({f"{pp} bara": [water_content(tt, pp) * LB_MMSCF_TO_MG_SM3 for tt in temps]
                          for pp in (10, 30, 70, 100, 150)}, index=temps)
    st.markdown("**Saturated water content [mg/Sm³] vs temperature [°C]**")
    st.line_chart(curve)


def page_hydrate():
    st.header("❄️ Hydrate inhibitor dosing (Hammerschmidt)")
    inhib = {"Methanol (MeOH)": (32.04, 1297, 792), "Monoethylene glycol (MEG)": (62.07, 1500, 1113)}
    c1, c2 = st.columns(2)
    with c1:
        name = st.selectbox("Inhibitor", list(inhib))
        t_hyd = st.number_input("Hydrate formation temperature at line pressure [°C]", -30.0, 40.0, 18.0)
        t_min = st.number_input("Minimum operating temperature [°C]", -40.0, 40.0, 4.0)
        margin = st.number_input("Design margin [°C]", 0.0, 10.0, 3.0)
        water = st.number_input("Water to inhibit (free + condensed) [m³/d]", 0.0, 1e5, 50.0)
        lean = st.number_input("Lean inhibitor concentration [wt %]", 50.0, 100.0,
                               100.0 if name.startswith("Methanol") else 90.0)
    M, K, rho_i = inhib[name]
    dt = t_hyd - t_min + margin
    with c2:
        st.metric("Required suppression ΔT", f"{dt:.1f} °C")
        if dt <= 0:
            st.success("No inhibitor needed: operating temperature is outside the hydrate zone.")
            return
        w = 100 * dt * M / (K + dt * M)
        st.metric("Inhibitor in water phase (rich)", f"{w:.1f} wt %")
        if lean <= w:
            st.error("Lean concentration must be higher than the required rich concentration.")
            return
        m_inj = water * 1000 * w / (lean - w)              # kg/d of lean solution
        rho_mix = lean / 100 * rho_i + (1 - lean / 100) * 1000
        st.metric("Lean inhibitor injection", f"{m_inj:,.0f} kg/d", f"{m_inj / rho_mix * 1000 / 24:,.0f} L/h",
                  delta_color="off")
        if name.startswith("Methanol") and w > 25:
            st.warning("Hammerschmidt under-predicts above ~25 wt % MeOH; check with Nielsen–Bucklin.")
        st.caption("Excludes methanol losses to the gas and condensate phases, which can be significant.")


def page_line_sizing():
    st.header("📏 Gas line sizing")
    c1, c2, c3 = st.columns(3)
    unit = c1.selectbox("Flow unit", ["MMSCFD", "MSm³/d", "Sm³/h", "Nm³/h", "kg/h"])
    q = c1.number_input("Gas flow", 0.0001, 1e9, 50.0)
    mw = c1.number_input("Molecular weight [kg/kmol]", 2.0, 200.0, 18.5)
    p = c2.number_input("Pressure [bara]", 1.0, 700.0, 70.0)
    t = c2.number_input("Temperature [°C]", -100.0, 300.0, 40.0)
    z = c2.number_input("Z-factor", 0.2, 2.0, 0.88)
    d_mm = c3.number_input("Pipe ID [mm]", 10.0, 2000.0, 254.5)
    mu = c3.number_input("Gas viscosity [cP]", 0.005, 0.1, 0.012, format="%.3f")
    v_max = c3.number_input("Max. allowed velocity [m/s]", 1.0, 60.0, 20.0)
    m = to_kmolh(q, unit, mw) * mw / 3600                       # kg/s
    rho = p * 1e5 * mw / (z * R_U * 1000 * (t + 273.15))
    qa = m / rho
    d = d_mm / 1000
    v = qa / (math.pi * d * d / 4)
    ve = 122 / math.sqrt(rho)                                   # API RP 14E, C = 100
    re = rho * v * d / (mu * 1e-3)
    f = 0.25 / math.log10(0.045e-3 / (3.7 * d) + 5.74 / re ** 0.9) ** 2
    dp_km = f * (1000 / d) * rho * v * v / 2 / 1e5
    k = st.columns(5)
    k[0].metric("Actual flow", f"{qa * 3600:,.0f} m³/h")
    k[1].metric("Gas density", f"{rho:.2f} kg/m³")
    k[2].metric("Velocity", f"{v:.2f} m/s")
    k[3].metric("ρv²", f"{rho * v * v:,.0f} Pa")
    k[4].metric("ΔP (approx.)", f"{dp_km:.3f} bar/km")
    v_lim = min(v_max, ve)
    if v > ve:
        st.error(f"Velocity exceeds erosional velocity {ve:.1f} m/s (API RP 14E, C = 100).")
    elif v > v_max:
        st.warning(f"Velocity above the {v_max:g} m/s limit.")
    else:
        st.success(f"Velocity OK (limit {v_lim:.1f} m/s, erosional {ve:.1f} m/s).")
    d_min = math.sqrt(4 * qa / (math.pi * v_lim)) * 1000
    pick = next((f'{n}" (ID ≈ {i} mm)' for n, i in NPS_ID if i >= d_min), "larger than 36\"")
    st.info(f"Minimum ID for {v_lim:.1f} m/s: **{d_min:.0f} mm** → smallest standard size: **{pick}** "
            "(STD/Sch 40 wall, approx.)")


def page_compressor():
    st.header("⚙️ Compressor power & discharge temperature")
    c1, c2, c3 = st.columns(3)
    unit = c1.selectbox("Flow unit", ["MMSCFD", "MSm³/d", "Sm³/h", "Nm³/h", "kg/h"])
    q = c1.number_input("Gas flow", 0.0001, 1e9, 50.0)
    mw = c1.number_input("Molecular weight [kg/kmol]", 2.0, 200.0, 18.5)
    p1 = c2.number_input("Suction pressure [bara]", 0.5, 500.0, 20.0)
    p2 = c2.number_input("Discharge pressure [bara]", 0.6, 1000.0, 70.0)
    t1 = c2.number_input("Suction temperature [°C]", -50.0, 150.0, 35.0)
    k = c3.number_input("Cp/Cv (k)", 1.05, 1.67, 1.27)
    z = c3.number_input("Average Z", 0.5, 1.2, 0.95)
    eta = c3.number_input("Isentropic efficiency [%]", 40.0, 100.0, 75.0) / 100
    stages = c3.number_input("Stages (intercooled)", 1, 6, 1)
    t_ic = c3.number_input("Intercooler outlet [°C]", -20.0, 100.0, 40.0)
    if p2 <= p1:
        st.error("Discharge pressure must be higher than suction pressure.")
        return
    m = to_kmolh(q, unit, mw) * mw / 3600
    r = (p2 / p1) ** (1 / stages)
    x = (k - 1) / k
    rows, total = [], 0.0
    for i in range(int(stages)):
        tin = (t1 if i == 0 else t_ic) + 273.15
        head = z * R_U / mw * tin / x * (r ** x - 1)            # kJ/kg isentropic
        power = m * head / eta                                  # kW
        tout = tin * (1 + (r ** x - 1) / eta) - 273.15
        total += power
        rows.append({"Stage": i + 1, "P in [bara]": p1 * r ** i, "P out [bara]": p1 * r ** (i + 1),
                     "Ratio": r, "T out [°C]": tout, "Head [kJ/kg]": head, "Gas power [kW]": power})
    res = pd.DataFrame(rows)
    a, b, c = st.columns(3)
    a.metric("Total gas power", f"{total:,.0f} kW", f"{total / 0.7457:,.0f} hp", delta_color="off")
    b.metric("Ratio per stage", f"{r:.2f}")
    c.metric("Max discharge T", f"{res['T out [°C]'].max():.0f} °C")
    st.dataframe(res.round(2), hide_index=True, use_container_width=True)
    if res["T out [°C]"].max() > 150:
        st.warning("Discharge temperature above ~150 °C: consider more stages or intercooling.")
    if r > 4:
        st.warning("Ratio per stage above ~4: consider adding a stage.")
    st.caption("Add ~2–5 % for mechanical losses to get driver shaft power.")


def page_daily():
    st.header("🏠 Everyday tools")
    tabs = st.tabs(["💰 Loan / EMI", "％ Percentage", "⚖️ BMI", "📅 Dates & age", "⛽ Trip fuel", "🍽️ Bill split"])
    with tabs[0]:
        c1, c2 = st.columns(2)
        pr = c1.number_input("Loan amount", 0.0, 1e10, 100000.0, 1000.0)
        rate = c1.number_input("Annual interest rate [%]", 0.0, 50.0, 5.0)
        yrs = c1.number_input("Term [years]", 0.5, 40.0, 5.0, 0.5)
        n = round(yrs * 12)
        i = rate / 1200
        emi = pr / n if i == 0 else pr * i * (1 + i) ** n / ((1 + i) ** n - 1)
        c2.metric("Monthly payment", f"{emi:,.2f}")
        c2.metric("Total interest", f"{emi * n - pr:,.2f}")
        c2.metric("Total paid", f"{emi * n:,.2f}")
    with tabs[1]:
        c1, c2, c3 = st.columns(3)
        x = c1.number_input("X [%]", value=15.0)
        y = c1.number_input("of Y", value=200.0)
        c1.metric(f"{x:g} % of {y:g}", fmt(x * y / 100))
        a = c2.number_input("A", value=30.0)
        b = c2.number_input("is what % of B", value=120.0)
        c2.metric("Result", f"{a / b * 100:.2f} %" if b else "–")
        old = c3.number_input("Old value", value=80.0)
        new = c3.number_input("New value", value=100.0)
        c3.metric("Change", f"{(new - old) / old * 100:+.2f} %" if old else "–")
    with tabs[2]:
        c1, c2 = st.columns(2)
        wt = c1.number_input("Weight [kg]", 10.0, 400.0, 75.0)
        ht = c1.number_input("Height [cm]", 50.0, 250.0, 175.0)
        bmi = wt / (ht / 100) ** 2
        cat = ("Underweight" if bmi < 18.5 else "Normal" if bmi < 25 else "Overweight" if bmi < 30 else "Obese")
        c2.metric("BMI", f"{bmi:.1f}", cat, delta_color="off")
        c2.caption(f"Healthy weight for your height (BMI 18.5–25): "
                   f"{18.5 * (ht / 100) ** 2:.1f}–{25 * (ht / 100) ** 2:.1f} kg")
    with tabs[3]:
        c1, c2, c3 = st.columns(3)
        dob = c1.date_input("Date of birth", date(1990, 1, 1), min_value=date(1900, 1, 1))
        today = date.today()
        yrs = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
        c1.metric("Age", f"{yrs} years", f"{(today - dob).days:,} days", delta_color="off")
        d1 = c2.date_input("From", today)
        d2 = c2.date_input("To", today + timedelta(days=30))
        c2.metric("Days between", f"{(d2 - d1).days:,}", f"{(d2 - d1).days / 7:.1f} weeks", delta_color="off")
        start = c3.date_input("Start date", today, key="start")
        add = c3.number_input("Add days (negative to subtract)", -100000, 100000, 90)
        c3.metric("Result", (start + timedelta(days=int(add))).strftime("%a %d %b %Y"))
    with tabs[4]:
        c1, c2 = st.columns(2)
        dist = c1.number_input("Distance [km]", 0.0, 1e5, 300.0)
        cons = c1.number_input("Consumption [L/100 km]", 1.0, 50.0, 9.0)
        price = c1.number_input("Fuel price per litre", 0.0, 100.0, 2.0)
        ppl = c1.number_input("People sharing", 1, 50, 1)
        litres = dist * cons / 100
        c2.metric("Fuel needed", f"{litres:.1f} L")
        c2.metric("Trip cost", f"{litres * price:,.2f}")
        c2.metric("Per person", f"{litres * price / ppl:,.2f}")
    with tabs[5]:
        c1, c2 = st.columns(2)
        bill = c1.number_input("Bill amount", 0.0, 1e7, 250.0)
        tip = c1.slider("Tip / service [%]", 0, 30, 10)
        ppl2 = c1.number_input("People", 1, 100, 4, key="ppl2")
        tot = bill * (1 + tip / 100)
        c2.metric("Total with tip", f"{tot:,.2f}")
        c2.metric("Per person", f"{tot / ppl2:,.2f}")


# =============================================================== Navigation
PAGES = {
    "🔄 Unit converter": page_converter,
    "🧪 Gas properties": page_gas_props,
    "💧 Water content & dew point": page_water,
    "❄️ Hydrate inhibitor": page_hydrate,
    "📏 Gas line sizing": page_line_sizing,
    "⚙️ Compressor": page_compressor,
    "🏠 Everyday tools": page_daily,
}
st.sidebar.title("🛠️ Process Toolbox")
choice = st.sidebar.radio("Tools", list(PAGES))
st.sidebar.caption("Screening-level correlations. Verify critical results with a process simulator.")
PAGES[choice]()
