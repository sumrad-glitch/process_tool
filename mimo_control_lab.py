"""
Multivariable (MIMO) Process Control Lab – an interactive learning tool
=======================================================================
A 2x2 process  y = G(s) u  with first-order-plus-dead-time (FOPDT) elements:

    G_ij(s) = K_ij * exp(-theta_ij * s) / (tau_ij * s + 1)

Learn: interaction · relative gain array (RGA) · pairing · multiloop PI tuning ·
static decoupling · model predictive control (DMC) · model mismatch.

Run (Windows Command Prompt):
    py -m pip install streamlit numpy pandas matplotlib
    py -m streamlit run mimo_control_lab.py
"""
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="MIMO Control Lab", page_icon="🎛️", layout="wide")
BLUE, RED, GREEN, ORANGE, GREY = "#1e5aa8", "#c0392b", "#27ae60", "#e67e22", "#7f8c8d"
DT, TS = 0.25, 1.0                         # plant step and MPC sample time [min]
IDX = np.array([[0, 1], [0, 1]])           # IDX[i, j] = j  (picks input j for element ij)

# ============================================================ Process presets
PRESETS = {
    "Wood–Berry distillation column": dict(
        K=[[12.8, -18.9], [6.6, -19.4]], tau=[[16.7, 21.0], [10.9, 14.4]], theta=[[1, 3], [7, 3]],
        u=["Reflux R", "Steam S"], y=["x_D (top purity)", "x_B (bottom purity)"],
        note="Classic benchmark (Wood & Berry, 1973): strong interaction, λ₁₁ ≈ 2."),
    "Weakly interacting 2×2": dict(
        K=[[2.0, 0.3], [0.4, 1.5]], tau=[[10, 12], [8, 9]], theta=[[2, 4], [3, 2]],
        u=["u₁", "u₂"], y=["y₁", "y₂"], note="Almost two independent loops (λ₁₁ ≈ 1.04): multiloop PI works well."),
    "Pairing trap (diagonal is wrong)": dict(
        K=[[1.0, 2.0], [2.0, 1.0]], tau=[[5, 6], [6, 5]], theta=[[1, 1], [1, 1]],
        u=["u₁", "u₂"], y=["y₁", "y₂"], note="λ₁₁ is negative: pairing u₁–y₁ makes integral control unstable."),
}
DEFAULT = "Wood–Berry distillation column"
for p, (i, j) in zip(range(4), [(0, 0), (0, 1), (1, 0), (1, 1)]):
    st.session_state.setdefault(f"K{i}{j}", float(PRESETS[DEFAULT]["K"][i][j]))
    st.session_state.setdefault(f"T{i}{j}", float(PRESETS[DEFAULT]["tau"][i][j]))
    st.session_state.setdefault(f"D{i}{j}", float(PRESETS[DEFAULT]["theta"][i][j]))
st.session_state.setdefault("preset_name", DEFAULT)


def apply_preset():
    P = PRESETS[st.session_state["preset_name"]]
    for i in range(2):
        for j in range(2):
            st.session_state[f"K{i}{j}"] = float(P["K"][i][j])
            st.session_state[f"T{i}{j}"] = float(P["tau"][i][j])
            st.session_state[f"D{i}{j}"] = float(P["theta"][i][j])


def model():
    g = lambda p: np.array([[st.session_state[f"{p}{i}{j}"] for j in range(2)] for i in range(2)], dtype=float)
    return g("K"), g("T"), g("D")


# ============================================================ Core maths
def rga(K):
    return K * np.linalg.inv(K).T


def niederlinski(K, pair):
    Kp = K[:, pair]
    return float(np.linalg.det(Kp) / np.prod(np.diag(Kp)))


def simc_tuning(K, tau, th, pair, tc_mult, tc_min, detune):
    Kc, Ti = np.zeros(2), np.zeros(2)
    for i in range(2):
        j = pair[i]
        tc = max(tc_mult * th[i, j], tc_min)
        Kc[i] = tau[i, j] / (K[i, j] * (tc + th[i, j])) / detune
        Ti[i] = min(tau[i, j], 4 * (tc + th[i, j])) * detune
    return Kc, Ti


def scen_r(s, t):
    return np.array([s["r1"] if t >= s["t1"] else 0.0, s["r2"] if t >= s["t2"] else 0.0])


def scen_d(s, t):
    return np.array([s["d1"] if t >= s["td"] else 0.0, 0.0])


def simulate_pi(Kp, taup, thp, pair, Kc, Ti, auto, s, D=None, umax=None):
    n = int(s["t_end"] / DT)
    nd = np.round(thp / DT).astype(int)
    a = np.exp(-DT / taup)
    hist, x, integ = np.zeros((2, int(nd.max()) + 1)), np.zeros((2, 2)), np.zeros(2)
    T, Y, U, Rr = np.arange(n) * DT, np.full((n, 2), np.nan), np.zeros((n, 2)), np.zeros((n, 2))
    for k in range(n):
        r, y = scen_r(s, T[k]), x.sum(1) + scen_d(s, T[k])
        e = r - y
        v = np.array([Kc[i] * (e[i] + integ[i]) if auto[i] else 0.0 for i in range(2)])
        if D is not None:
            u = D @ v
        else:
            u = np.zeros(2)
            for i in range(2):
                u[pair[i]] = v[i]
        sat = False
        if umax:
            sat = bool(np.any(np.abs(u) >= umax))
            u = np.clip(u, -umax, umax)
        if not sat:
            integ += np.where(auto, e * DT / Ti, 0.0)
        hist[:, 1:] = hist[:, :-1]
        hist[:, 0] = u
        x = a * x + (1 - a) * Kp * hist[IDX, nd]
        Y[k], U[k], Rr[k] = y, u, r
        if np.max(np.abs(y)) > 1e3:
            break
    return dict(T=T, Y=Y, U=U, R=Rr)


def free_resp(xm, hm, am, Km, ndm, P):
    x, h, out = xm.copy(), hm.copy(), np.zeros((P, 2))
    for p in range(P):
        h[:, 1:] = h[:, :-1]
        x = am * x + (1 - am) * Km * h[IDX, ndm]
        out[p] = x.sum(1)
    return out


def simulate_mpc(Kp, taup, thp, Km, taum, thm, s, P, M, Qw, Rw, umax=None):
    sub, n = int(round(TS / DT)), int(s["t_end"] / DT)
    am, ndm = np.exp(-TS / taum), np.round(thm / TS).astype(int)
    S = np.zeros((2, 2, P))
    for i in range(2):
        for j in range(2):
            for k in range(1, P + 1):
                S[i, j, k - 1] = Km[i, j] * (1 - am[i, j] ** (k - ndm[i, j])) if k > ndm[i, j] else 0.0
    A = np.zeros((2 * P, 2 * M))
    for i in range(2):
        for j in range(2):
            for p in range(P):
                for m in range(min(p + 1, M)):
                    A[i * P + p, j * M + m] = S[i, j, p - m]
    Qd, Rd = np.diag(np.repeat(Qw, P)), np.diag(np.repeat(Rw, M))
    Gm = np.linalg.solve(A.T @ Qd @ A + Rd, A.T @ Qd)
    nd, a = np.round(thp / DT).astype(int), np.exp(-DT / taup)
    xm, hm = np.zeros((2, 2)), np.zeros((2, int(ndm.max()) + 1))
    x, hist, u = np.zeros((2, 2)), np.zeros((2, int(nd.max()) + 1)), np.zeros(2)
    T, Y, U, Rr = np.arange(n) * DT, np.full((n, 2), np.nan), np.zeros((n, 2)), np.zeros((n, 2))
    for k in range(n):
        t = T[k]
        r, y = scen_r(s, t), x.sum(1) + scen_d(s, t)
        if k % sub == 0:
            bias = y - xm.sum(1)
            E = r[None, :] - free_resp(xm, hm, am, Km, ndm, P) - bias[None, :]
            dU = Gm @ np.concatenate([E[:, 0], E[:, 1]])
            u = u + np.array([dU[0], dU[M]])
            if umax:
                u = np.clip(u, -umax, umax)
            hm[:, 1:] = hm[:, :-1]
            hm[:, 0] = u
            xm = am * xm + (1 - am) * Km * hm[IDX, ndm]
        hist[:, 1:] = hist[:, :-1]
        hist[:, 0] = u
        x = a * x + (1 - a) * Kp * hist[IDX, nd]
        Y[k], U[k], Rr[k] = y, u, r
        if np.max(np.abs(y)) > 1e3:
            break
    return dict(T=T, Y=Y, U=U, R=Rr)


def metrics(res, s):
    T, Y, R, U = res["T"], res["Y"], res["R"], res["U"]
    if not np.isfinite(Y).all():
        return dict(stable=False)
    w1, w2 = (T >= s["t1"]) & (T < s["t2"]), T >= s["t2"]
    return dict(stable=True, iae1=float(np.sum(np.abs(R[:, 0] - Y[:, 0])) * DT),
                iae2=float(np.sum(np.abs(R[:, 1] - Y[:, 1])) * DT),
                peak2=float(np.max(np.abs(Y[w1, 1] - R[w1, 1]))) if w1.any() else 0.0,
                peak1=float(np.max(np.abs(Y[w2, 0] - R[w2, 0]))) if w2.any() else 0.0,
                tv=float(np.sum(np.abs(np.diff(U, axis=0)))))


def plot_runs(runs, names):
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 6.4), sharex=True)
    first = runs[0][0]
    for i in range(2):
        ax[0, i].step(first["T"], first["R"][:, i], color="k", ls=":", label="set-point")
        ax[0, i].set(title=f"Output y{i + 1}: {names['y'][i]}", ylabel="deviation")
        ax[1, i].set(title=f"Input u{i + 1}: {names['u'][i]}", xlabel="time [min]", ylabel="deviation")
        for res, lab, col in runs:
            ax[0, i].plot(res["T"], np.clip(res["Y"][:, i], -5, 5), color=col, label=lab)
            ax[1, i].plot(res["T"], np.clip(res["U"][:, i], -5, 5), color=col)
        for a_ in ax[:, i]:
            a_.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def metric_table(rows):
    df = pd.DataFrame(rows, columns=["Controller", "IAE y₁", "IAE y₂", "Peak y₂ after y₁ step",
                                     "Peak y₁ after y₂ step", "Input movement"])
    st.dataframe(df, hide_index=True, use_container_width=True)


def row(name, m):
    if not m["stable"]:
        return (name, "unstable", "–", "–", "–", "–")
    return (name, f"{m['iae1']:.1f}", f"{m['iae2']:.1f}", f"{m['peak2']:.3f}", f"{m['peak1']:.3f}", f"{m['tv']:.2f}")


# ============================================================ Sidebar: process & scenario
sb = st.sidebar
sb.title("🎛️ MIMO Control Lab")
sb.selectbox("Process", list(PRESETS), key="preset_name", on_change=apply_preset)
sb.caption(PRESETS[st.session_state["preset_name"]]["note"])
sb.markdown("**Transfer-function elements** · K (gain), τ (time constant, min), θ (dead time, min)")
for i in range(2):
    for j in range(2):
        c = sb.columns(3)
        c[0].number_input(f"K{i + 1}{j + 1}", step=0.1, format="%.2f", key=f"K{i}{j}")
        c[1].number_input(f"τ{i + 1}{j + 1}", min_value=0.5, step=0.5, format="%.1f", key=f"T{i}{j}")
        c[2].number_input(f"θ{i + 1}{j + 1}", min_value=0.0, step=1.0, format="%.1f", key=f"D{i}{j}")
sb.divider()
sb.markdown("**Scenario**")
scen = dict(
    t_end=sb.slider("Simulation length [min]", 100, 600, 300, 20),
    r1=sb.slider("Set-point step on y₁", -2.0, 2.0, 1.0, 0.1),
    t1=sb.slider("…at time [min]", 0, 100, 10),
    r2=sb.slider("Set-point step on y₂", -2.0, 2.0, 1.0, 0.1),
    t2=sb.slider("…at time [min] ", 20, 400, 150),
    d1=sb.slider("Output disturbance on y₁", -2.0, 2.0, 0.0, 0.1),
    td=sb.slider("…at time [min]  ", 0, 400, 250))
gain_err = sb.slider("Plant gain error vs. model [%]", -60, 60, 0, 5)
delay_err = sb.slider("Plant dead-time error [%]", -50, 100, 0, 10)
use_lim = sb.checkbox("Limit input magnitude", False)
umax = sb.slider("Input limit ±", 0.1, 5.0, 1.0, 0.1, disabled=not use_lim) if use_lim else None

K, TAU, TH = model()
NAMES = {k: PRESETS[st.session_state["preset_name"]][k] for k in ("u", "y")}
Kp_, Tp_, Dp_ = K * (1 + gain_err / 100), TAU, TH * (1 + delay_err / 100)       # "true" plant
singular = abs(np.linalg.det(K)) < 1e-9

SECTIONS = ["📘 1 · Learn", "🔗 2 · Interaction & RGA", "📈 3 · Open-loop responses", "🔁 4 · Multiloop PI",
            "✂️ 5 · Decoupling", "🔮 6 · MPC", "📝 7 · Quiz"]
sec = st.radio("Section", SECTIONS, horizontal=True, label_visibility="collapsed")
st.title("Multivariable Process Control Lab")
st.caption(f"Inputs: {', '.join(NAMES['u'])} → Outputs: {', '.join(NAMES['y'])}")


# ============================================================ 1 Learn
def sec_learn():
    st.header("What is multivariable control?")
    st.markdown("Most real units have **several inputs affecting several outputs**. In a distillation column, "
                "changing reflux alters *both* top and bottom purity. That cross-effect is **interaction**.")
    st.latex(r"\begin{bmatrix}y_1\\y_2\end{bmatrix}=\underbrace{\begin{bmatrix}G_{11}(s)&G_{12}(s)\\G_{21}(s)&G_{22}(s)\end{bmatrix}}_{G(s)}"
             r"\begin{bmatrix}u_1\\u_2\end{bmatrix},\qquad G_{ij}(s)=\frac{K_{ij}e^{-\theta_{ij}s}}{\tau_{ij}s+1}")
    st.markdown("**Learning path (use the section tabs above):**")
    st.markdown(
        "1. **Interaction & RGA**: how strongly do loops fight, and which input should control which output?\n"
        "2. **Open-loop responses**: see the cross-effects directly.\n"
        "3. **Multiloop PI**: two ordinary PI controllers; tune, detune, switch a loop to manual and watch.\n"
        "4. **Decoupling**: cancel steady-state interaction with a matrix `D`.\n"
        "5. **MPC**: one optimiser that knows the whole model and handles all variables together.\n"
        "6. **Model mismatch** (sidebar): real plants never match the model; see which strategies survive.")
    c1, c2 = st.columns(2)
    c1.markdown("##### Key formulas")
    c1.latex(r"\Lambda=K\circ(K^{-1})^{\top},\qquad \lambda_{11}=\frac{1}{1-\dfrac{K_{12}K_{21}}{K_{11}K_{22}}}")
    c1.latex(r"NI=\frac{\det K}{\prod_i K_{ii}}\;(\text{pairing on the diagonal})")
    c1.latex(r"D=K^{-1}\,\mathrm{diag}(K_{11},K_{22})\quad(\text{static decoupler})")
    c2.markdown("##### Rules of thumb")
    c2.markdown("- Pair inputs and outputs with **λ close to 1 and positive**.\n- **λ < 0** → that pairing is "
                "unstable with integral action.\n- **λ ≫ 1** → strong interaction; loops must be detuned.\n"
                "- Big condition number → ill-conditioned: decouplers and inverses become fragile.\n"
                "- Dead time sets the achievable speed; MPC cannot beat it.")


# ============================================================ 2 RGA
def sec_rga():
    st.header("Interaction & the Relative Gain Array")
    if singular:
        st.error("The gain matrix is singular (det K = 0): the outputs cannot be controlled independently.")
        return
    L = rga(K)
    kappa = float(np.linalg.cond(K))
    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.markdown("**Steady-state gain matrix K** and **RGA Λ**")
        st.dataframe(pd.DataFrame(K, index=NAMES["y"], columns=NAMES["u"]).round(3))
        st.dataframe(pd.DataFrame(L, index=NAMES["y"], columns=NAMES["u"]).round(3))
        st.latex(rf"\lambda_{{11}}=\frac{{1}}{{1-\frac{{({K[0, 1]:.2f})({K[1, 0]:.2f})}}{{({K[0, 0]:.2f})({K[1, 1]:.2f})}}}}={L[0, 0]:.3f}")
        st.metric("Condition number κ(K)", f"{kappa:.1f}", "ill-conditioned" if kappa > 10 else "well-conditioned",
                  delta_color="inverse" if kappa > 10 else "normal")
        rows = []
        for nm, pair in (("Diagonal  (u₁→y₁, u₂→y₂)", [0, 1]), ("Off-diagonal (u₁→y₂, u₂→y₁)", [1, 0])):
            lam = L[0, pair[0]]
            ni = niederlinski(K, pair)
            verdict = "✗ unstable with integral action" if (lam < 0 or ni < 0) else (
                "✓ good" if 0.67 <= lam <= 1.5 else "⚠ strong interaction")
            rows.append((nm, round(lam, 3), round(ni, 3), verdict))
        st.dataframe(pd.DataFrame(rows, columns=["Pairing", "λ of the pair", "Niederlinski NI", "Verdict"]),
                     hide_index=True)
        best = "diagonal" if L[0, 0] >= 0.5 else "off-diagonal"
        st.success(f"Recommended pairing: **{best}**")
    with c2:
        fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
        kap = np.r_[np.linspace(-4, 0.97, 200), np.linspace(1.03, 4, 200)]
        lam = 1 / (1 - kap)
        for seg in (kap < 1, kap > 1):
            ax[0].plot(kap[seg], np.clip(lam[seg], -6, 6), color=BLUE)
        cur = K[0, 1] * K[1, 0] / (K[0, 0] * K[1, 1])
        ax[0].plot(cur, np.clip(L[0, 0], -6, 6), "o", color=RED, ms=10)
        ax[0].axhspan(0.67, 1.5, color=GREEN, alpha=0.15)
        ax[0].axhline(0, color="k", lw=0.8)
        ax[0].axvline(1, color=GREY, ls=":")
        ax[0].set(ylim=(-6, 6), xlabel="interaction ratio  K₁₂K₂₁/(K₁₁K₂₂)", ylabel="λ₁₁",
                  title="λ₁₁ vs. interaction (green = good pairing)")
        ax[0].grid(alpha=0.3)
        ax[1].bar(["Loop 1 gain,\nloop 2 OPEN", "Loop 1 gain,\nloop 2 CLOSED"], [K[0, 0], K[0, 0] / L[0, 0]],
                  color=[BLUE, ORANGE])
        ax[1].axhline(0, color="k", lw=0.8)
        ax[1].set(title="Effect of the other loop on loop 1's gain")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.markdown(f"Closing the other loop multiplies the apparent gain of loop 1 by **1/λ₁₁ = {1 / L[0, 0]:.2f}**. "
                    "If λ is negative the gain even **changes sign**, so a controller tuned with loop 2 open "
                    "pushes the wrong way once loop 2 is closed.")


# ============================================================ 3 Open loop
def sec_open():
    st.header("Open-loop step responses: seeing the interaction")
    t = np.linspace(0, 150, 600)
    resp = lambda i, j, a: a * Kp_[i, j] * np.where(t > Dp_[i, j], 1 - np.exp(-np.maximum(t - Dp_[i, j], 0) / Tp_[i, j]), 0)
    c1, c2 = st.columns(2)
    a1 = c1.slider("Step in u₁", -2.0, 2.0, 1.0, 0.1, key="ol_a1")
    a2 = c2.slider("Step in u₂", -2.0, 2.0, 0.0, 0.1, key="ol_a2")
    fig, ax = plt.subplots(2, 3, figsize=(13, 6), sharex=True)
    for i in range(2):
        ax[i, 0].plot(t, resp(i, 0, 1), color=BLUE)
        ax[i, 0].set_title(f"G{i + 1}1: effect of u₁ (unit step) on y{i + 1}", fontsize=9)
        ax[i, 1].plot(t, resp(i, 1, 1), color=ORANGE)
        ax[i, 1].set_title(f"G{i + 1}2: effect of u₂ (unit step) on y{i + 1}", fontsize=9)
        ax[i, 2].plot(t, resp(i, 0, a1), "--", color=BLUE, lw=1, label="from u₁")
        ax[i, 2].plot(t, resp(i, 1, a2), "--", color=ORANGE, lw=1, label="from u₂")
        ax[i, 2].plot(t, resp(i, 0, a1) + resp(i, 1, a2), color=RED, lw=2, label="total")
        ax[i, 2].set_title(f"Combined effect on y{i + 1} (superposition)", fontsize=9)
        for a_ in ax[i]:
            a_.grid(alpha=0.3)
    ax[0, 2].legend(fontsize=8)
    ax[1, 0].set_xlabel("time [min]")
    ax[1, 1].set_xlabel("time [min]")
    ax[1, 2].set_xlabel("time [min]")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Linear systems obey superposition: effects of the two inputs simply add. Compare the size of the "
               "off-diagonal responses (G12, G21) with the diagonal ones: that is the interaction. Note the different "
               "dead times: the controller must wait θ before seeing any effect.")


# ============================================================ 4 Multiloop PI
def sec_pi():
    st.header("Multiloop PI control")
    st.markdown("Two independent PI controllers. Each is tuned with the **SIMC rules** from its own paired element: "
                "`Kc = τ / (K(τc + θ))`, `τI = min(τ, 4(τc + θ))`: ignoring the other loop. Then see what interaction does.")
    if singular:
        st.error("Singular gain matrix.")
        return
    c1, c2, c3, c4 = st.columns(4)
    pairing = c1.radio("Pairing", ["Diagonal (u₁→y₁, u₂→y₂)", "Off-diagonal (u₁→y₂, u₂→y₁)"], key="pi_pair")
    pair = [0, 1] if pairing.startswith("Diagonal") else [1, 0]
    tcm = c2.slider("Aggressiveness: τc = x · θ", 0.5, 6.0, 2.0, 0.25, key="pi_tc")
    det = c3.slider("Detuning factor F (÷Kc, ×τI)", 1.0, 6.0, 1.0, 0.25, key="pi_det")
    a1 = c4.checkbox("Loop 1 in AUTO", True, key="pi_a1")
    a2 = c4.checkbox("Loop 2 in AUTO", True, key="pi_a2")
    Kc, Ti = simc_tuning(K, TAU, TH, pair, tcm, 1.0, det)
    L = rga(K)
    lam = L[0, pair[0]]
    ni = niederlinski(K, pair)
    m = st.columns(5)
    m[0].metric("Kc₁ / τI₁", f"{Kc[0]:.3f} / {Ti[0]:.1f}")
    m[1].metric("Kc₂ / τI₂", f"{Kc[1]:.3f} / {Ti[1]:.1f}")
    m[2].metric("λ of pairing", f"{lam:.2f}")
    m[3].metric("Niederlinski NI", f"{ni:.2f}", "needs NI > 0", delta_color="off")
    m[4].metric("Condition number", f"{np.linalg.cond(K):.1f}")
    if lam < 0 or ni < 0:
        st.error("This pairing has a negative relative gain / Niederlinski index: with both loops in AUTO it is "
                 "unstable whatever the tuning.")
    res = simulate_pi(Kp_, Tp_, Dp_, pair, Kc, Ti, np.array([a1, a2]), scen, umax=umax)
    runs = [(res, "multiloop PI", BLUE)]
    if a1 and a2:
        alone = simulate_pi(Kp_, Tp_, Dp_, pair, Kc, Ti, np.array([True, False]), scen, umax=umax)
        runs.append((alone, "loop 1 alone (loop 2 manual)", GREEN))
    plot_runs(runs, NAMES)
    metric_table([row("Multiloop PI", metrics(res, scen))])
    st.caption("Experiments: (1) Wood–Berry at F = 1: tracking is fast, but stepping y₁ knocks y₂ off its set-point by "
               "about 0.7 (see 'Peak y₂ after y₁ step'). (2) Raise F: the interaction peak shrinks but everything gets "
               "slower: the classic detuning trade-off. (3) Untick 'Loop 2 in AUTO' to compare with loop 1 alone: "
               "the extra wobble is interaction. (4) Select the 'Pairing trap' process and try both pairings. "
               "(5) Increase the sidebar gain/dead-time errors until the loops oscillate.")


# ============================================================ 5 Decoupling
def sec_decoupling():
    st.header("Static decoupling")
    st.markdown("Insert a matrix `D` between controllers and plant: `u = D v`. Choosing `D = K⁻¹ diag(K₁₁, K₂₂)` "
                "makes the steady-state plant seen by the controllers **diagonal**, so a change in `v₁` moves only `y₁` "
                "(after settling). Dynamic differences (delays, time constants) leave some transient interaction.")
    if singular:
        st.error("Singular gain matrix.")
        return
    c1, c2, c3 = st.columns(3)
    tcm = c1.slider("Aggressiveness: τc = x · θ", 0.5, 6.0, 2.0, 0.25, key="dc_tc")
    det = c2.slider("Detuning factor F", 1.0, 6.0, 1.0, 0.25, key="dc_det")
    Dm = np.linalg.inv(K) @ np.diag(np.diag(K))
    c3.markdown("**Decoupler D**")
    c3.dataframe(pd.DataFrame(Dm, columns=["v₁", "v₂"], index=["u₁", "u₂"]).round(3))
    Kc, Ti = simc_tuning(K, TAU, TH, [0, 1], tcm, 1.0, det)
    plain = simulate_pi(Kp_, Tp_, Dp_, [0, 1], Kc, Ti, np.array([True, True]), scen, umax=umax)
    dec = simulate_pi(Kp_, Tp_, Dp_, [0, 1], Kc, Ti, np.array([True, True]), scen, D=Dm, umax=umax)
    plot_runs([(plain, "no decoupler", RED), (dec, "static decoupler", GREEN)], NAMES)
    metric_table([row("Multiloop PI", metrics(plain, scen)), row("PI + static decoupler", metrics(dec, scen))])
    st.info("**What to look for:** the decoupler cuts the integrated error (IAE) because steady-state interaction is gone, "
            "but the *transient* peak on the other output can stay high: the two paths have different dead times "
            "(for Wood–Berry 1 vs 7 min), which a static matrix cannot cancel. It also moves the inputs much harder.")
    st.warning("**Decoupler fragility:** `D` uses the inverse of K. For ill-conditioned plants (large κ) or when the real "
               "gains differ from the model, errors are amplified. Use the sidebar *gain error* slider (try +30 %) and "
               f"watch the input movement and peaks grow. Current κ(K) = {np.linalg.cond(K):.1f}.")


# ============================================================ 6 MPC
def sec_mpc():
    st.header("Model predictive control (DMC)")
    st.markdown("At every minute the controller (1) predicts outputs over a horizon using the model, (2) solves a "
                "least-squares problem for the best future input moves, (3) applies only the first move, and repeats. "
                "It handles interaction, delays and several variables at once.")
    st.latex(r"\min_{\Delta U}\;\|\mathbf r-\hat{\mathbf y}_{free}-A\,\Delta U\|_Q^2+\|\Delta U\|_R^2"
             r"\;\Rightarrow\;\Delta U=(A^{\top}QA+R)^{-1}A^{\top}Q\,\mathbf e")
    c1, c2, c3, c4 = st.columns(4)
    P = c1.slider("Prediction horizon P [min]", 10, 80, 40, key="mp_P")
    M = c2.slider("Control moves M", 1, 15, 5, key="mp_M")
    Rw = c3.select_slider("Move suppression R", [0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0], 1.0, key="mp_R")
    q1 = c4.slider("Weight on y₁", 0.1, 5.0, 1.0, 0.1, key="mp_q1")
    q2 = c4.slider("Weight on y₂", 0.1, 5.0, 1.0, 0.1, key="mp_q2")
    mpc = simulate_mpc(Kp_, Tp_, Dp_, K, TAU, TH, scen, P, M, np.array([q1, q2]), np.array([Rw, Rw]), umax)
    pair = [0, 1] if (not singular and rga(K)[0, 0] >= 0.5) else [1, 0]
    Kc, Ti = simc_tuning(K, TAU, TH, pair, 2.0, 1.0, 1.0)
    pi = simulate_pi(Kp_, Tp_, Dp_, pair, Kc, Ti, np.array([True, True]), scen, umax=umax)
    plot_runs([(pi, "multiloop PI (SIMC, τc = 2θ)", ORANGE), (mpc, "MPC", BLUE)], NAMES)
    metric_table([row("Multiloop PI", metrics(pi, scen)), row("MPC", metrics(mpc, scen))])
    st.caption("Try: set R = 0.1 or less and add a +50 % dead-time error in the sidebar: aggressive MPC becomes "
               "unstable, while R = 1 stays well-behaved. Robustness against model mismatch is bought with move "
               "suppression. Also try M = 1, a gain error of ±30 %, and an output disturbance (MPC's bias correction "
               "rejects it). Input limits are applied by clipping, not by a full constrained QP.")


# ============================================================ 7 Quiz
QUIZ = [
    ("Relative gain λ₁₁ = 1 means…", ["Loops are strongly coupled", "Loop 1 is unaffected by closing loop 2",
                                       "The pairing is unstable", "The plant is singular"], 1,
     "λ = 1 means closing the other loop does not change this loop's gain: no steady-state interaction."),
    ("A pairing with negative λ should be…", ["Used with high gain", "Avoided: integral control will be unstable",
                                               "Preferred", "Detuned only a little"], 1,
     "Negative λ means the gain changes sign when the other loop closes; no tuning can fix it."),
    ("The Niederlinski index of a pairing must be…", ["< 0", "= 0", "> 0", "> 10"], 2,
     "NI < 0 guarantees instability with integral action (it is a necessary stability condition)."),
    ("In the Wood–Berry column λ₁₁ ≈ 2. This means…", ["No interaction", "Closing loop 2 roughly halves loop 1's gain",
                                                      "Loop 1 is unstable", "Gains are equal"], 1,
     "The apparent gain becomes K₁₁/λ₁₁ ≈ half."),
    ("Detuning a multiloop PI system (smaller Kc, larger τI) mainly…", ["Speeds up the response",
                                                                        "Improves stability at the cost of speed",
                                                                        "Removes interaction", "Changes pairing"], 1,
     "Detuning reduces loop gains so interaction cannot drive the system unstable, but responses are slower."),
    ("A static decoupler D = K⁻¹diag(K) is most risky when…", ["κ(K) is small", "The plant is ill-conditioned and the model is wrong",
                                                              "Gains are accurate", "There are no delays"], 1,
     "Inverting a nearly singular matrix amplifies model errors."),
    ("What does MPC apply at each step?", ["All planned moves", "Only the first move, then re-optimises",
                                           "A fixed PID", "Random moves"], 1,
     "Receding horizon: apply the first move, measure, and solve again."),
    ("What limits how fast ANY controller can respond?", ["Sample time", "Process dead time", "Controller type",
                                                           "Number of loops"], 1,
     "Nothing you do at the input is seen at the output before θ has elapsed.")]


def sec_quiz():
    st.header("Quiz")
    with st.form("quiz"):
        ans = [st.radio(f"**Q{i + 1}. {q}**", o, index=None, key=f"mq{i}") for i, (q, o, _, _) in enumerate(QUIZ)]
        done = st.form_submit_button("Check answers")
    if done:
        score = 0
        for i, ((q, o, ok, why), a) in enumerate(zip(QUIZ, ans)):
            if a == o[ok]:
                score += 1
                st.success(f"Q{i + 1} ✓ {why}")
            else:
                st.error(f"Q{i + 1} ✗ Correct: **{o[ok]}**. {why}")
        st.metric("Score", f"{score} / {len(QUIZ)}")


PAGES = {"📘 1 · Learn": sec_learn, "🔗 2 · Interaction & RGA": sec_rga, "📈 3 · Open-loop responses": sec_open,
         "🔁 4 · Multiloop PI": sec_pi, "✂️ 5 · Decoupling": sec_decoupling, "🔮 6 · MPC": sec_mpc,
         "📝 7 · Quiz": sec_quiz}
PAGES[sec]()
