"""
Flow Assurance Simulator – Streamlit app
========================================
Steady-state multiphase pipeline screening:
Beggs & Brill pressure drop / holdup / flow regime, heat loss + Joule-Thomson,
hydrate, wax and erosional-velocity checks, plus a turndown sensitivity study.

Run (Windows Command Prompt):
    py -m pip install streamlit numpy pandas matplotlib
    py -m streamlit run flow_assurance_app.py
"""
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import streamlit as st

G, R = 9.81, 8.314
REGIMES = ["Segregated", "Transition", "Intermittent (slug)", "Distributed"]
REG_COLORS = ["#2980b9", "#95a5a6", "#e67e22", "#27ae60"]


# ---------------------------------------------------------------- Step 1: physics
def z_factor(p_bar, t_k, sg):
    """Papay Z-factor with Sutton pseudo-critical properties."""
    tpc = (169.2 + 349.5 * sg - 74.0 * sg ** 2) * 5 / 9
    ppc = (756.8 - 131.0 * sg - 3.6 * sg ** 2) * 0.0689476
    pr, tr = p_bar / ppc, t_k / tpc
    return max(1 - 3.52 * pr / 10 ** (0.9813 * tr) + 0.274 * pr ** 2 / 10 ** (0.8157 * tr), 0.3)


def hydrate_t(p_bar, c):
    return c["hyd_a"] * math.log(max(p_bar, 1.0)) + c["hyd_b"]


def beggs_brill(vsl, vsg, d, theta, rho_l, rho_g, mu_l, mu_g, eps, sigma=0.025):
    vm = vsl + vsg
    lam = min(max(vsl / vm, 1e-6), 1.0)
    fr = vm ** 2 / (G * d)
    L1, L2 = 316 * lam ** 0.302, 0.0009252 * lam ** -2.4684
    L3, L4 = 0.1 * lam ** -1.4516, 0.5 * lam ** -6.738
    if (lam < 0.01 and fr < L1) or (lam >= 0.01 and fr < L2):
        reg = 0
    elif lam >= 0.01 and L2 <= fr <= L3:
        reg = 1
    elif (0.01 <= lam < 0.4 and L3 < fr <= L1) or (lam >= 0.4 and L3 < fr <= L4):
        reg = 2
    else:
        reg = 3
    nlv = vsl * (rho_l / (G * sigma)) ** 0.25

    def holdup(r):  # 0 segregated, 1 intermittent, 2 distributed
        a, b, c = [(0.98, 0.4846, 0.0868), (0.845, 0.5351, 0.0173), (1.065, 0.5824, 0.0609)][r]
        hl0 = max(a * lam ** b / fr ** c, lam)
        if theta < 0:
            k = (4.70, -0.3692, 0.1244, -0.5056)
        else:
            k = [(0.011, -3.768, 3.539, -1.614), (2.96, 0.305, -0.4473, 0.0978), None][r]
        C = 0.0 if k is None else max(
            (1 - lam) * math.log(k[0] * lam ** k[1] * max(nlv, 1e-9) ** k[2] * fr ** k[3]), 0.0)
        s18 = math.sin(1.8 * theta)
        return min(max(hl0 * (1 + C * (s18 - s18 ** 3 / 3)), 1e-4), 1.0)

    if reg == 1:
        A = (L3 - fr) / (L3 - L2)
        hl = A * holdup(0) + (1 - A) * holdup(1)
    else:
        hl = holdup({0: 0, 2: 1, 3: 2}[reg])

    rho_n = rho_l * lam + rho_g * (1 - lam)
    mu_n = mu_l * lam + mu_g * (1 - lam)
    re = rho_n * vm * d / mu_n
    fn = 0.25 / math.log10(eps / (3.7 * d) + 5.74 / re ** 0.9) ** 2 if re > 2300 else 64 / re
    y = lam / hl ** 2
    if 1 < y < 1.2:
        s = math.log(2.2 * y - 1.2)
    else:
        ly = math.log(y)
        s = ly / (-0.0523 + 3.182 * ly - 0.8725 * ly ** 2 + 0.01853 * ly ** 4)
    rho_s = rho_l * hl + rho_g * (1 - hl)
    dpdl = rho_s * G * math.sin(theta) + fn * math.exp(s) * rho_n * vm ** 2 / (2 * d)
    return dpdl, hl, reg, vm, rho_n


def simulate(c, pts):
    """March along the profile; returns (DataFrame, error message or None)."""
    d = c["d"] / 1000
    area, eps = math.pi * d * d / 4, c["rough"] / 1000
    M = 0.02897 * c["sg"]
    mg = c["qg"] * 1e6 * 1.225 * c["sg"] / 86400
    qo, qw = c["qo"] / 86400, c["qw"] / 86400
    ql = qo + qw
    mo, mw = qo * c["rho_o"], qw * c["rho_w"]
    rho_l = (mo + mw) / ql
    mu_l = (qo * c["mu_o"] + qw * c["mu_w"]) / ql * 1e-3
    m = mg + mo + mw
    xg = mg / m
    cp = (mg * 2200 + mo * 2100 + mw * 4180) / m
    P, T, s, rows, err = c["p_in"], c["t_in"], 0.0, [], None

    for (x0, z0), (x1, z1) in zip(pts, pts[1:]):
        dx, dz = (x1 - x0) * 1000, z1 - z0
        leg, theta = math.hypot(dx, dz), math.atan2(dz, dx)
        n = max(1, math.ceil(leg / 100))
        dl = leg / n
        for i in range(n):
            tk_ = T + 273.15
            rho_g = P * 1e5 * M / (z_factor(P, tk_, c["sg"]) * R * tk_)
            dpdl, hl, reg, vm, rho_n = beggs_brill(
                ql / area, mg / rho_g / area, d, theta, rho_l, rho_g, mu_l, 1.5e-5, eps)
            rows.append(dict(s=s / 1000, z=z0 + dz * i / n, p=P, t=T, hl=hl, reg=reg,
                             vm=vm, ve=122 / math.sqrt(rho_n), th=hydrate_t(P, c), vol=hl * area * dl))
            dp = dpdl * dl / 1e5
            P -= dp
            T = c["t_amb"] + (T - c["t_amb"]) * math.exp(-c["u"] * math.pi * d * dl / (m * cp))
            T -= 0.45 * dp * xg                                  # Joule-Thomson (approx.)
            s += dl
            if P < 1.5:
                err = f"Pressure fell below 1.5 bara at {s / 1000:.1f} km – the line cannot deliver this rate."
                break
        if err:
            break
    if not err:
        rows.append({**rows[-1], "s": s / 1000, "z": pts[-1][1], "p": P, "t": T,
                     "th": hydrate_t(P, c), "vol": 0.0})
    return pd.DataFrame(rows), err


# ---------------------------------------------------------------- Step 2: page & inputs
st.set_page_config(page_title="Flow Assurance Simulator", page_icon="🛢️", layout="wide")
st.title("🛢️ Flow Assurance Simulator")
st.caption("Steady-state multiphase pipeline screening · Beggs & Brill · hydrate, wax, slugging & erosion checks")

sb = st.sidebar
sb.header("Input data")
c = {}
with sb.expander("Production rates", expanded=True):
    c["qg"] = st.number_input("Gas rate [MSm³/d]", 0.01, 50.0, 2.0, 0.1)
    c["qo"] = st.number_input("Oil rate [Sm³/d]", 0.0, 50000.0, 2000.0, 100.0)
    c["qw"] = st.number_input("Water rate [Sm³/d]", 0.0, 50000.0, 500.0, 100.0)
with sb.expander("Inlet & environment", expanded=True):
    c["p_in"] = st.number_input("Inlet pressure [bara]", 2.0, 1000.0, 120.0, 5.0)
    c["t_in"] = st.number_input("Inlet temperature [°C]", -20.0, 200.0, 70.0, 1.0)
    c["t_amb"] = st.number_input("Ambient / seabed T [°C]", -10.0, 50.0, 4.0, 1.0)
with sb.expander("Pipe"):
    c["d"] = st.number_input("Pipe ID [mm]", 25.0, 1500.0, 254.0, 10.0)
    c["rough"] = st.number_input("Roughness [mm]", 0.0, 5.0, 0.045, 0.005, format="%.3f")
    c["u"] = st.number_input("Overall U-value [W/m²K]", 0.1, 100.0, 5.0, 0.5)
with sb.expander("Fluid properties"):
    c["sg"] = st.number_input("Gas specific gravity [-]", 0.55, 1.5, 0.7, 0.01)
    c["rho_o"] = st.number_input("Oil density [kg/m³]", 600.0, 1000.0, 820.0, 10.0)
    c["rho_w"] = st.number_input("Water density [kg/m³]", 990.0, 1200.0, 1025.0, 5.0)
    c["mu_o"] = st.number_input("Oil viscosity [cP]", 0.1, 1000.0, 2.0, 0.5)
    c["mu_w"] = st.number_input("Water viscosity [cP]", 0.1, 5.0, 0.6, 0.1)
with sb.expander("Hydrate & wax"):
    c["wat"] = st.number_input("Wax appearance T [°C]", -20.0, 80.0, 30.0, 1.0)
    st.caption("Hydrate curve: T_hyd = A · ln(P[bara]) + B")
    c["hyd_a"] = st.number_input("Hydrate curve A", 0.0, 30.0, 7.0, 0.1)
    c["hyd_b"] = st.number_input("Hydrate curve B", -60.0, 30.0, -13.5, 0.5)

st.subheader("Pipeline profile")
st.caption("Edit the table like OLGA geometry: add or remove rows. Distance must increase.")
default_prof = pd.DataFrame({"Distance [km]": [0, 5, 12, 18, 24, 24.4],
                             "Elevation [m]": [-350, -380, -360, -400, -390, 0]})
prof = st.data_editor(default_prof, num_rows="dynamic", use_container_width=False, key="profile")
pts = [tuple(r) for r in prof.dropna().astype(float).itertuples(index=False)]

if c["qo"] + c["qw"] <= 0:
    st.error("Total liquid rate must be greater than zero.")
    st.stop()
if len(pts) < 2 or any(b[0] <= a[0] for a, b in zip(pts, pts[1:])):
    st.error("The profile needs at least 2 points with strictly increasing distance.")
    st.stop()

# ---------------------------------------------------------------- Step 3: run
df, err = simulate(c, pts)
if err:
    st.error("⚠ " + err)

margin = df["t"] - df["th"]
slug = (df["reg"].iloc[:-1] == 2).mean() * 100
ratio = (df["vm"] / df["ve"]).max()

k = st.columns(5)
k[0].metric("Arrival pressure", f"{df['p'].iloc[-1]:.1f} bara", f"-{c['p_in'] - df['p'].iloc[-1]:.1f} bar ΔP")
k[1].metric("Arrival temperature", f"{df['t'].iloc[-1]:.1f} °C")
k[2].metric("Min hydrate margin", f"{margin.min():.1f} °C")
k[3].metric("Liquid inventory", f"{df['vol'].sum():.0f} m³")
k[4].metric("Slug flow", f"{slug:.0f} % of line")

# ---------------------------------------------------------------- Step 4: checks
chk = st.columns(4)
if margin.min() < 0:
    chk[0].error(f"Hydrates: inside hydrate zone from {df['s'][margin < 0].iloc[0]:.1f} km. "
                 "Consider MEG/methanol or insulation.")
else:
    chk[0].success(f"Hydrates: OK, min margin {margin.min():.1f} °C")
below = df["t"] < c["wat"]
if below.any():
    chk[1].warning(f"Wax: below WAT from {df['s'][below].iloc[0]:.1f} km")
else:
    chk[1].success("Wax: fluid stays above WAT")
if slug > 0:
    chk[2].warning("Slugging: intermittent flow predicted – check slug catcher sizing")
else:
    chk[2].success("Slugging: no slug regime predicted")
if ratio > 1:
    chk[3].error(f"Erosion: v/v_e = {ratio:.2f}, above API RP 14E")
else:
    chk[3].success(f"Erosion: OK, max v/v_e = {ratio:.2f}")

# ---------------------------------------------------------------- Step 5: tabs
tab_plot, tab_data, tab_sens = st.tabs(["📈 Profiles", "📋 Data table", "🔁 Turndown sensitivity"])

with tab_plot:
    fig, ax = plt.subplots(4, 1, sharex=True, figsize=(11, 10))
    s = df["s"]
    ax[0].plot(s, df["z"], color="#555", lw=1)
    ax[0].scatter(s, df["z"], c=[REG_COLORS[int(r)] for r in df["reg"]], s=10, zorder=3)
    ax[0].legend(handles=[Line2D([], [], marker="o", ls="", color=col, label=n)
                          for n, col in zip(REGIMES, REG_COLORS)], fontsize=8, ncol=4, loc="lower left")
    ax[0].set(ylabel="Elevation [m]", title="Pipeline profile & flow regime")
    ax[1].plot(s, df["p"], color="crimson")
    ax[1].set_ylabel("Pressure [bara]")
    ax[2].plot(s, df["t"], color="darkorange", label="Fluid T")
    ax[2].plot(s, df["th"], "--", color="purple", label="Hydrate T")
    ax[2].axhline(c["wat"], ls=":", color="brown", label="WAT")
    ax[2].fill_between(s, df["t"], df["th"], where=df["t"] < df["th"], interpolate=True,
                       color="red", alpha=0.25, label="Hydrate risk")
    ax[2].set_ylabel("Temperature [°C]")
    ax[2].legend(fontsize=8, loc="upper right")
    l1 = ax[3].plot(s, df["hl"], color="#2980b9", label="Liquid holdup")
    ax[3].set(ylabel="Holdup [-]", ylim=(0, 1), xlabel="Distance [km]")
    ax4 = ax[3].twinx()
    l2 = ax4.plot(s, df["vm"], color="green", label="Mixture velocity")
    l3 = ax4.plot(s, df["ve"], "--", color="red", label="Erosional velocity")
    ax4.set_ylabel("Velocity [m/s]")
    ax[3].legend(handles=l1 + l2 + l3, fontsize=8, loc="upper left")
    for x in ax:
        x.grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)

with tab_data:
    out = df.assign(regime=df["reg"].map(lambda r: REGIMES[int(r)])).drop(columns="reg").rename(columns={
        "s": "Distance [km]", "z": "Elevation [m]", "p": "Pressure [bara]", "t": "Temperature [°C]",
        "hl": "Holdup [-]", "vm": "Mixture vel. [m/s]", "ve": "Erosional vel. [m/s]",
        "th": "Hydrate T [°C]", "vol": "Liquid vol. [m³]", "regime": "Flow regime"})
    st.dataframe(out.round(3), use_container_width=True, height=420)
    st.download_button("⬇ Download results (CSV)", out.to_csv(index=False).encode(),
                       "flow_assurance_results.csv", "text/csv")

with tab_sens:
    st.caption("Scales gas, oil and water rates together to show turndown / ramp-up behaviour.")
    lo, hi = st.slider("Flow range [% of design rate]", 10, 200, (20, 150), 10)
    res = []
    for pct in range(lo, hi + 1, 10):
        cc = {**c, "qg": c["qg"] * pct / 100, "qo": c["qo"] * pct / 100, "qw": c["qw"] * pct / 100}
        d2, e2 = simulate(cc, pts)
        res.append({"Rate [%]": pct,
                    "Arrival P [bara]": np.nan if e2 else d2["p"].iloc[-1],
                    "Arrival T [°C]": np.nan if e2 else d2["t"].iloc[-1],
                    "Min hydrate margin [°C]": (d2["t"] - d2["th"]).min(),
                    "Liquid inventory [m³]": d2["vol"].sum(),
                    "Slug flow [%]": (d2["reg"].iloc[:-1] == 2).mean() * 100})
    sens = pd.DataFrame(res).set_index("Rate [%]")
    a, b = st.columns(2)
    a.markdown("**Arrival pressure [bara]**")
    a.line_chart(sens["Arrival P [bara]"])
    b.markdown("**Min hydrate margin [°C]** (below 0 = hydrate risk)")
    b.line_chart(sens["Min hydrate margin [°C]"])
    a.markdown("**Liquid inventory [m³]** (rises at turndown)")
    a.line_chart(sens["Liquid inventory [m³]"])
    b.markdown("**Arrival temperature [°C]**")
    b.line_chart(sens["Arrival T [°C]"])
    st.dataframe(sens.round(2), use_container_width=True)

st.caption("Screening tool only: black-oil without mass transfer, constant liquid properties, "
           "Papay Z-factor, simplified hydrate curve. Not a substitute for transient simulation.")
