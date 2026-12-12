"""
ChemE AI Lab – AI mathematics applied to chemical engineering
=============================================================
Ten interactive examples, one per chemical-engineering subject, each pairing
an engineering problem with the AI / data-science mathematics behind the solution.
(All data are synthetic, generated from known physics so you can see when a
model succeeds or fails.)

Run (Windows Command Prompt):
    py -m pip install streamlit numpy pandas matplotlib
    py -m streamlit run cheme_ai_lab.py
"""
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ChemE AI Lab", page_icon="⚗️", layout="wide")
BLUE, RED, GREEN, ORANGE, GREY = "#1e5aa8", "#c0392b", "#27ae60", "#e67e22", "#7f8c8d"
R_GAS = 8.314


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def r2(y, yh):
    return float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))


def rmse(y, yh):
    return float(np.sqrt(np.mean((y - yh) ** 2)))


def tcrit(dof):
    return float(np.interp(dof, [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 60],
                           [12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.31, 2.23, 2.13, 2.09, 2.04, 2.00]))


def phi_cdf(z):
    return 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))


# ============================================================ Home
def page_home():
    st.title("⚗️ ChemE AI Lab")
    st.markdown("How do the mathematics behind AI help chemical engineers? Each module takes a **real ChE problem**, "
                "solves it with a **data-driven method**, and shows the calculation. Most also show where purely "
                "data-driven models fail and why *physics knowledge still matters*.")
    st.table(pd.DataFrame({
        "ChE subject": ["Thermodynamics", "Fluid mechanics", "Heat transfer", "Mass transfer / separations",
                        "Reaction engineering", "Process control", "Process monitoring", "Soft sensors",
                        "Process optimisation", "Process safety"],
        "Engineering problem": ["Vapour-pressure correlation", "Friction-factor surrogate for pressure drop",
                                "Heat-exchanger fouling & cleaning schedule", "Adsorption isotherm selection",
                                "Kinetic parameters with uncertainty", "Step-test model & PID tuning",
                                "Fault detection from plant data", "Infer product purity from temperatures",
                                "Find best reactor temperature in few experiments", "Runaway-reaction risk classifier"],
        "AI / maths technique": ["Linear least squares, overfitting", "Neural network (Adam), surrogate models",
                                 "Nonlinear least squares, extrapolation", "Model comparison (AIC)",
                                 "Regression, covariance, Monte Carlo", "System identification, optimisation",
                                 "PCA, Hotelling T², SPE", "Ridge regression, bias–variance",
                                 "Gaussian process + Bayesian optimisation", "Logistic regression (Newton), thresholds"]}))
    st.subheader("Rules of thumb for AI in chemical engineering")
    st.markdown(
        "- **Physics first, data second:** features like `1/T` or `ln k` encode known laws and extrapolate far better "
        "than black boxes.\n"
        "- **Never trust a model outside its training range** (see modules 1, 2, 3, 5).\n"
        "- **Validate on data the model has not seen,** and report uncertainty, not only a best-fit number.\n"
        "- **Match the error cost to the consequence:** a missed runaway is far worse than a false alarm (module 10).\n"
        "- **Garbage in, garbage out:** instrument noise, drift, units and sampling matter more than the algorithm.")


# ============================================================ 1 Thermodynamics
def antoine(tc):
    return 10 ** (6.90565 - 1211.033 / (220.79 + tc))                       # benzene, mmHg, °C


def page_thermo():
    st.header("1 · Thermodynamics: fitting vapour-pressure data (benzene)")
    st.markdown("**AI maths:** linear least squares (normal equation), overfitting, extrapolation. "
                "Physics says `ln P = a + b/T` (Clausius–Clapeyron). Compare it with a flexible black-box polynomial.")
    st.latex(r"\hat{\boldsymbol\theta}=(X^{\top}X)^{-1}X^{\top}\mathbf y")
    c1, c2 = st.columns([1, 1.6])
    with c1:
        lo, hi = st.slider("Measured temperature range [°C]", 10, 100, (20, 70), key="th_rng")
        n = st.slider("Data points", 4, 30, 10, key="th_n")
        noise = st.slider("Measurement noise [%]", 0.0, 10.0, 3.0, 0.5, key="th_noise")
        phys = st.radio("Model", ["Physics-based: ln P = a + b/T", "Black box: polynomial in T"], key="th_model")
        is_phys = phys.startswith("Physics")
        deg = st.slider("Polynomial degree", 1, 9, 5, key="th_deg", disabled=is_phys)
        seed = st.number_input("Seed", 0, 999, 3, key="th_seed")
    rng = np.random.default_rng(int(seed))
    T = np.linspace(lo, hi, n)
    P = antoine(T) * (1 + noise / 100 * rng.normal(size=n))
    Tg = np.linspace(0, 120, 241)
    if is_phys:
        th = np.linalg.lstsq(np.c_[np.ones(n), 1 / (T + 273.15)], np.log(P), rcond=None)[0]

        def pred(t):
            return np.exp(th[0] + th[1] / (t + 273.15))
    else:
        mu, sd = T.mean(), T.std()
        th = np.linalg.lstsq(np.vander((T - mu) / sd, deg + 1, increasing=True), P, rcond=None)[0]

        def pred(t):
            return np.vander((t - mu) / sd, deg + 1, increasing=True) @ th
    inside = (Tg >= lo) & (Tg <= hi)
    rel = np.abs(pred(Tg) - antoine(Tg)) / antoine(Tg) * 100
    cross = np.where((pred(Tg[:-1]) - 760) * (pred(Tg[1:]) - 760) < 0)[0]
    if is_phys:
        tb = th[1] / (math.log(760) - th[0]) - 273.15
    elif len(cross):
        i = cross[0]
        tb = Tg[i] + (760 - pred(Tg)[i]) / (pred(Tg)[i + 1] - pred(Tg)[i]) * (Tg[i + 1] - Tg[i])
    else:
        tb = float("nan")
    with c1:
        st.metric("Mean error inside data range", f"{rel[inside].mean():.1f} %")
        st.metric("Worst error outside range (0–120 °C)", f"{min(rel[~inside].max(), 1e6):,.1f} %")
        st.metric("Predicted normal boiling point", f"{tb:.1f} °C", f"true 80.1 °C", delta_color="off")
        if is_phys:
            st.latex(rf"\ln P={th[0]:.3f}{th[1]:+.1f}/T\;\Rightarrow\;\Delta H_{{vap}}=-bR={-th[1] * R_GAS / 1000:.1f}\ \text{{kJ/mol}}")
        elif deg + 1 > n:
            st.warning("More parameters than data points: the fit interpolates the noise exactly.")
    with c2:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.axvspan(lo, hi, color="#eaf2f8", label="measured range")
        ax.plot(Tg, antoine(Tg), "k--", label="true (Antoine)")
        ax.plot(Tg, pred(Tg), color=RED if not is_phys else GREEN, lw=2, label="fitted model")
        ax.plot(T, P, "o", color=BLUE, label="noisy data")
        ax.set(xlabel="Temperature [°C]", ylabel="Vapour pressure [mmHg]", ylim=(-300, 3000))
        ax.legend()
        ax.grid(alpha=0.3)
        show(fig)
    st.caption("Try: polynomial degree 6–9 with 10 points (perfect inside, wild outside) · then switch to the "
               "physics model, which stays accurate far beyond the data and yields ΔHvap as a bonus.")


# ============================================================ 2 Fluid mechanics (neural-network surrogate)
def colebrook(re, rr):
    f = 0.25 / np.log10(rr / 3.7 + 5.74 / re ** 0.9) ** 2
    for _ in range(60):
        f = 1 / (-2 * np.log10(rr / 3.7 + 2.51 / (re * np.sqrt(f)))) ** 2
    return f


def mlp_predict(X, Ws, bs):
    a = X
    for i, (W, b) in enumerate(zip(Ws, bs)):
        a = a @ W + b
        if i < len(Ws) - 1:
            a = np.tanh(a)
    return a


def adam_mlp(X, y, sizes, epochs, lr, seed):
    rng = np.random.default_rng(seed)
    Ws = [rng.normal(0, 1 / np.sqrt(a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
    bs = [np.zeros(b) for b in sizes[1:]]
    P = Ws + bs
    m = [np.zeros_like(p) for p in P]
    v = [np.zeros_like(p) for p in P]
    L, hist, n = len(Ws), [], len(X)
    for t in range(1, epochs + 1):
        acts = [X]
        for i in range(L):
            z = acts[-1] @ Ws[i] + bs[i]
            acts.append(np.tanh(z) if i < L - 1 else z)
        err = acts[-1] - y
        hist.append(float(np.mean(err ** 2)))
        dz = 2 * err / n
        gW, gb = [None] * L, [None] * L
        for i in reversed(range(L)):
            gW[i], gb[i] = acts[i].T @ dz, dz.sum(0)
            if i > 0:
                dz = (dz @ Ws[i].T) * (1 - acts[i] ** 2)
        for j, g in enumerate(gW + gb):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            P[j] -= lr * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)
    return Ws, bs, hist


def scale_in(re, rr):
    return np.c_[(np.log10(re) - 5.8) / 1.27, (np.log10(rr) + 3.65) / 1.36]


@st.cache_data(show_spinner=False)
def train_friction(hidden, epochs, n, seed):
    rng = np.random.default_rng(seed)
    lre, lrr = rng.uniform(3.6, 8, n), rng.uniform(-6, -1.3, n)
    X = scale_in(10 ** lre, 10 ** lrr)
    y = np.log10(colebrook(10 ** lre, 10 ** lrr))
    ym, ys = float(y.mean()), float(y.std())
    ntr = int(0.8 * n)
    Ws, bs, hist = adam_mlp(X[:ntr], ((y - ym) / ys).reshape(-1, 1)[:ntr], [2, hidden, hidden, 1], epochs, 0.01, seed)
    pred = mlp_predict(X[ntr:], Ws, bs).ravel() * ys + ym
    return Ws, bs, hist, ym, ys, y[ntr:], pred


def nn_f(re, rr, Ws, bs, ym, ys):
    return 10 ** (mlp_predict(scale_in(np.atleast_1d(re), np.atleast_1d(rr)), Ws, bs).ravel() * ys + ym)


def page_fluids():
    st.header("2 · Fluid mechanics: a neural-network surrogate for the friction factor")
    st.markdown("**AI maths:** neural network trained by backpropagation + Adam. The Colebrook equation is implicit "
                "(needs iteration); a trained surrogate gives `f` in one forward pass: useful when thousands of "
                "evaluations are needed (network optimisation, real-time simulation).")
    st.latex(r"\frac{1}{\sqrt f}=-2\log_{10}\!\left(\frac{\varepsilon/D}{3.7}+\frac{2.51}{Re\sqrt f}\right)")
    c1, c2, c3 = st.columns(3)
    hidden = c1.slider("Hidden neurons (2 layers)", 2, 32, 16, key="fl_h")
    epochs = c2.slider("Training epochs", 100, 4000, 2000, 100, key="fl_e")
    npts = c3.slider("Training samples", 50, 1500, 500, 50, key="fl_n")
    Ws, bs, hist, ym, ys, ytrue, ypred = train_friction(hidden, epochs, npts, 1)
    err = np.abs(10 ** ypred - 10 ** ytrue) / 10 ** ytrue * 100
    m = st.columns(3)
    m[0].metric("Test error (mean)", f"{err.mean():.2f} %")
    m[1].metric("Test error (max)", f"{err.max():.2f} %")
    m[2].metric("Final training loss", f"{hist[-1]:.2e}")
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
    re = np.logspace(3.7, 8, 120)
    for rr, col in ((1e-5, BLUE), (1e-3, GREEN), (1e-2, RED)):
        ax[0].loglog(re, colebrook(re, rr), color=col, label=f"ε/D = {rr:g}")
        ax[0].loglog(re, nn_f(re, np.full_like(re, rr), Ws, bs, ym, ys), "--", color="k", lw=1)
    ax[0].set(xlabel="Re", ylabel="f", title="Colebrook (solid) vs. NN (dashed)")
    ax[0].legend(fontsize=8)
    ax[1].plot(10 ** ytrue, 10 ** ypred, ".", color=BLUE)
    lim = [10 ** ytrue.min(), 10 ** ytrue.max()]
    ax[1].plot(lim, lim, "k--")
    ax[1].set(xlabel="true f (test set)", ylabel="NN f", title="Parity plot (unseen data)")
    ax[2].semilogy(hist, color=RED)
    ax[2].set(xlabel="epoch", ylabel="MSE", title="Training loss")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    show(fig)
    st.markdown("#### Pressure-drop calculator: surrogate vs. exact")
    c1, c2, c3 = st.columns(3)
    q = c1.number_input("Flow [m³/h]", 0.1, 20000.0, 200.0, key="fl_q")
    d = c1.number_input("Diameter [mm]", 5.0, 2000.0, 154.1, key="fl_d")
    ln_ = c2.number_input("Length [m]", 1.0, 100000.0, 500.0, key="fl_L")
    eps = c2.number_input("Roughness [mm]", 0.0001, 5.0, 0.045, format="%.4f", key="fl_eps")
    rho = c3.number_input("Density [kg/m³]", 1.0, 2000.0, 998.0, key="fl_rho")
    mu = c3.number_input("Viscosity [cP]", 0.01, 1000.0, 1.0, key="fl_mu")
    D = d / 1000
    v = q / 3600 / (math.pi * D * D / 4)
    re_ = rho * v * D / (mu * 1e-3)
    rr = eps / d
    if re_ < 4000:
        st.warning(f"Re = {re_:,.0f}: laminar/transitional. Use f = 64/Re = {64 / re_:.4f}; surrogate not valid.")
    else:
        fc = float(colebrook(np.array([re_]), np.array([rr]))[0])
        fn = float(nn_f(re_, rr, Ws, bs, ym, ys)[0])
        dp = lambda f: f * ln_ / D * rho * v * v / 2 / 1e5
        st.latex(rf"v={v:.2f}\ \text{{m/s}},\;Re={re_:,.0f},\;\varepsilon/D={rr:.2e}")
        st.latex(rf"f_{{Colebrook}}={fc:.5f},\;f_{{NN}}={fn:.5f}\;\Rightarrow\;"
                 rf"\Delta P=f\frac{{L}}{{D}}\frac{{\rho v^2}}{{2}}={dp(fc):.3f}\ \text{{bar}}\ (\text{{NN: }}{dp(fn):.3f}\ \text{{bar}})")
        if not (4e3 <= re_ <= 1e8 and 1e-6 <= rr <= 0.05):
            st.error("Outside the training domain (Re 4·10³–10⁸, ε/D 10⁻⁶–0.05): the NN is extrapolating!")


# ============================================================ 3 Heat transfer
def page_heat():
    st.header("3 · Heat transfer: exchanger fouling prediction")
    t1, t2 = st.tabs(["From plant data to U", "Fouling model & cleaning schedule"])
    with t1:
        c1, c2 = st.columns(2)
        with c1:
            thi = st.number_input("Hot in [°C]", value=150.0, key="ht_thi")
            tho = st.number_input("Hot out [°C]", value=90.0, key="ht_tho")
            tci = st.number_input("Cold in [°C]", value=30.0, key="ht_tci")
            tco = st.number_input("Cold out [°C]", value=80.0, key="ht_tco")
            qk = st.number_input("Duty Q [kW]", value=1500.0, key="ht_q")
            area = st.number_input("Area A [m²]", value=40.0, key="ht_a")
            uc = st.number_input("Clean U [W/m²K]", value=800.0, key="ht_uc")
        d1, d2 = thi - tco, tho - tci
        lmtd = d1 if abs(d1 - d2) < 1e-6 else (d1 - d2) / math.log(d1 / d2)
        u = qk * 1000 / (area * lmtd)
        with c2:
            st.latex(rf"\Delta T_1={thi:.0f}-{tco:.0f}={d1:.1f},\;\Delta T_2={tho:.0f}-{tci:.0f}={d2:.1f}")
            st.latex(rf"\text{{LMTD}}=\frac{{\Delta T_1-\Delta T_2}}{{\ln(\Delta T_1/\Delta T_2)}}={lmtd:.2f}\ \text{{K}}")
            st.latex(rf"U=\frac{{Q}}{{A\,\text{{LMTD}}}}=\frac{{{qk * 1000:,.0f}}}{{{area:.0f}\times{lmtd:.2f}}}={u:.1f}\ \text{{W/m}}^2\text{{K}}")
            st.latex(rf"R_f=\frac1U-\frac1{{U_{{clean}}}}={1 / u - 1 / uc:.2e}\ \text{{m}}^2\text{{K/W}}")
            st.caption("Computing U every day from historian data gives the fouling time series used in the next tab.")
    with t2:
        st.markdown("**AI maths:** nonlinear least squares for the Kern–Seaton asymptotic model "
                    "`Rf(t) = Rf∞ (1 − e^(−t/τ))`: for each trial τ the best Rf∞ is a linear least-squares problem, "
                    "so a 1-D grid search finds the optimum.")
        c1, c2 = st.columns([1, 1.7])
        with c1:
            rinf = st.slider("True Rf∞ [×10⁻⁴ m²K/W]", 1.0, 12.0, 6.0, 0.5, key="ht_rinf") * 1e-4
            tau = st.slider("True τ [days]", 10, 200, 60, key="ht_tau")
            ucl = st.slider("Clean U [W/m²K]", 400, 1500, 800, key="ht_uc2")
            umin = st.slider("Minimum acceptable U [W/m²K]", 300, 1000, 600, key="ht_umin")
            days = st.slider("Days of data observed", 10, 200, 40, key="ht_days")
            noise = st.slider("U measurement noise [%]", 0.0, 8.0, 2.0, 0.5, key="ht_noise")
            seed = st.number_input("Seed", 0, 999, 5, key="ht_seed")
        rng = np.random.default_rng(int(seed))
        t = np.arange(0, days + 1, 2.0)
        um = 1 / (1 / ucl + rinf * (1 - np.exp(-t / tau))) * (1 + noise / 100 * rng.normal(size=len(t)))
        y = 1 / um - 1 / ucl
        best = (1e99, 0, 0)
        for ta in np.linspace(5, 400, 800):
            g = 1 - np.exp(-t / ta)
            ri = float(g @ y / (g @ g))
            sse = float(np.sum((y - ri * g) ** 2))
            if sse < best[0]:
                best = (sse, ta, ri)
        _, ta_f, ri_f = best
        rmax = 1 / umin - 1 / ucl
        tp = np.linspace(0, 365, 366)
        u_fit = 1 / (1 / ucl + ri_f * (1 - np.exp(-tp / ta_f)))
        u_true = 1 / (1 / ucl + rinf * (1 - np.exp(-tp / tau)))

        def clean_day(r_inf, tau_):
            return -tau_ * math.log(1 - rmax / r_inf) if r_inf > rmax > 0 else float("inf")

        tf, tt = clean_day(ri_f, ta_f), clean_day(rinf, tau)
        with c1:
            st.latex(rf"\hat R_{{f\infty}}={ri_f:.2e},\;\hat\tau={ta_f:.0f}\ \text{{d}}")
            st.metric("Predicted cleaning day", "never" if math.isinf(tf) else f"day {tf:.0f}",
                      "true: never" if math.isinf(tt) else f"true: day {tt:.0f}", delta_color="off")
        with c2:
            fig, ax = plt.subplots(figsize=(8, 4.8))
            ax.axvspan(0, days, color="#eaf2f8", label="observed period")
            ax.plot(tp, u_true, "k--", label="true")
            ax.plot(tp, u_fit, color=GREEN, lw=2, label="fitted model")
            ax.plot(t, um, "o", color=BLUE, ms=4, label="daily U")
            ax.axhline(umin, color=RED, ls=":", label="cleaning limit")
            ax.set(xlabel="Days", ylabel="U [W/m²K]")
            ax.legend()
            ax.grid(alpha=0.3)
            show(fig)
        st.caption("With only 10–30 days of data the asymptote is poorly determined, so the predicted cleaning day "
                   "can be far off: collect more data or add physics (threshold fouling models).")


# ============================================================ 4 Mass transfer / adsorption
def page_adsorption():
    st.header("4 · Mass transfer & separations: choosing an adsorption isotherm")
    st.markdown("**AI maths:** model selection. Fit two candidate models and compare with the **Akaike information "
                "criterion** `AIC = n ln(SSE/n) + 2k`, which penalises complexity (lower is better).")
    c1, c2 = st.columns([1, 1.7])
    with c1:
        truth = st.radio("Truth generating the data", ["Langmuir", "Freundlich"], key="ad_truth")
        qm = st.slider("q_max [mmol/g] (Langmuir)", 1.0, 6.0, 3.5, 0.1, key="ad_qm")
        kl = st.slider("K [L/mmol] (Langmuir)", 0.1, 5.0, 0.8, 0.05, key="ad_k")
        n = st.slider("Data points", 5, 40, 12, key="ad_n")
        noise = st.slider("Noise [% of max q]", 0.0, 15.0, 4.0, 0.5, key="ad_noise")
        seed = st.number_input("Seed", 0, 999, 2, key="ad_seed")
    rng = np.random.default_rng(int(seed))
    C = np.geomspace(0.1, 10, n)
    q0 = qm * kl * C / (1 + kl * C) if truth == "Langmuir" else 2.0 * C ** 0.4
    q = np.maximum(q0 + noise / 100 * q0.max() * rng.normal(size=n), 1e-3)
    Kg = np.geomspace(0.005, 50, 900)
    G = Kg[:, None] * C[None, :] / (1 + Kg[:, None] * C[None, :])
    qm_g = (G @ q) / np.sum(G * G, axis=1)
    sse_g = np.sum((q[None, :] - qm_g[:, None] * G) ** 2, axis=1)
    i = int(np.argmin(sse_g))
    qm_f, k_f, sse_l = float(qm_g[i]), float(Kg[i]), float(sse_g[i])
    slope, icpt = np.polyfit(np.log(C), np.log(q), 1)
    kf_f, n_f = math.exp(icpt), 1 / slope
    fre = lambda c: kf_f * c ** slope
    lan = lambda c: qm_f * k_f * c / (1 + k_f * c)
    sse_f = float(np.sum((q - fre(C)) ** 2))
    aic_l, aic_f = n * math.log(sse_l / n) + 4, n * math.log(sse_f / n) + 4
    with c2:
        st.dataframe(pd.DataFrame({
            "Model": ["Langmuir", "Freundlich"],
            "Parameters": [f"q_max={qm_f:.2f}, K={k_f:.2f}", f"K_F={kf_f:.2f}, n={n_f:.2f}"],
            "R²": [r2(q, lan(C)), r2(q, fre(C))], "RMSE": [rmse(q, lan(C)), rmse(q, fre(C))],
            "AIC": [aic_l, aic_f]}).round(3), hide_index=True)
        win = "Langmuir" if aic_l < aic_f else "Freundlich"
        st.success(f"Preferred by AIC: **{win}** (ΔAIC = {abs(aic_l - aic_f):.1f}; |ΔAIC| < 2 means no clear winner)")
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
        cg = np.linspace(0.05, 12, 200)
        ax[0].plot(C, q, "o", color=BLUE, label="data")
        ax[0].plot(cg, qm_f * k_f * cg / (1 + k_f * cg), color=GREEN, label="Langmuir")
        ax[0].plot(cg, fre(cg), color=ORANGE, label="Freundlich")
        ax[0].set(xlabel="C [mmol/L]", ylabel="q [mmol/g]")
        ax[0].legend()
        ax[1].loglog(C, q, "o", color=BLUE)
        ax[1].loglog(cg, qm_f * k_f * cg / (1 + k_f * cg), color=GREEN)
        ax[1].loglog(cg, fre(cg), color=ORANGE)
        ax[1].set(xlabel="C", ylabel="q", title="log–log view")
        for a in ax:
            a.grid(alpha=0.3, which="both")
        fig.tight_layout()
        show(fig)
    st.markdown("#### Design use: adsorbent mass for a batch treatment")
    d1, d2, d3 = st.columns(3)
    v = d1.number_input("Volume to treat [L]", 1.0, 1e6, 1000.0, key="ad_v")
    c0 = d2.number_input("Feed concentration [mmol/L]", 0.1, 50.0, 8.0, key="ad_c0")
    ce = d3.number_input("Target concentration [mmol/L]", 0.05, 49.0, 1.0, key="ad_ce")
    qe = float((lan if win == "Langmuir" else fre)(ce))
    st.latex(rf"m=\frac{{V(C_0-C_e)}}{{q(C_e)}}=\frac{{{v:,.0f}({c0:.1f}-{ce:.1f})}}{{{qe:.2f}}}={v * (c0 - ce) / qe / 1000:,.2f}\ \text{{kg}}"
             rf"\quad(\text{{using {win}}})")
    if ce < C.min() or c0 > C.max():
        st.warning("Design concentrations lie outside the measured range: extrapolated isotherm.")


# ============================================================ 5 Reaction engineering
def page_kinetics():
    st.header("5 · Reaction engineering: kinetic parameters and their uncertainty")
    t1, t2 = st.tabs(["Arrhenius regression + uncertainty", "Fit k by gradient descent"])
    with t1:
        st.markdown("**AI maths:** regression with parameter **covariance** `Σ = s²(XᵀX)⁻¹`, then Monte-Carlo sampling "
                    "to propagate uncertainty to predictions. A good fit does not mean a reliable extrapolation.")
        c1, c2 = st.columns([1, 1.8])
        with c1:
            tlo, thi = st.slider("Temperature range of experiments [K]", 290, 420, (320, 360), key="ar_rng")
            n = st.slider("Experiments", 3, 20, 6, key="ar_n")
            noise = st.slider("Noise in k [%]", 1.0, 30.0, 10.0, 1.0, key="ar_noise")
            tp = st.slider("Predict k at T [K]", 280, 450, 400, key="ar_tp")
            seed = st.number_input("Seed", 0, 999, 8, key="ar_seed")
        rng = np.random.default_rng(int(seed))
        A, Ea = 1e7, 60e3
        T = np.linspace(tlo, thi, n)
        k = A * np.exp(-Ea / (R_GAS * T)) * np.exp(noise / 100 * rng.normal(size=n))
        X = np.c_[np.ones(n), 1 / T]
        th = np.linalg.lstsq(X, np.log(k), rcond=None)[0]
        dof = max(n - 2, 1)
        s2 = float(np.sum((np.log(k) - X @ th) ** 2) / dof)
        cov = s2 * np.linalg.inv(X.T @ X)
        se_ea = R_GAS * math.sqrt(cov[1, 1])
        ea_hat = -th[1] * R_GAS
        tc = tcrit(dof)
        draws = rng.multivariate_normal(th, cov, 600)
        Tg = np.linspace(280, 450, 120)
        kd = np.exp(np.c_[np.ones_like(Tg), 1 / Tg] @ draws.T)
        lo_b, hi_b = np.percentile(kd, [2.5, 97.5], axis=1)
        kp = np.exp(draws @ np.array([1, 1 / tp]))
        ktrue = A * math.exp(-Ea / (R_GAS * tp))
        with c1:
            st.latex(rf"E_a={ea_hat / 1000:.1f}\pm{tc * se_ea / 1000:.1f}\ \text{{kJ/mol (95\%)}}\quad(\text{{true }}60)")
            st.latex(rf"\ln A={th[0]:.2f}\;(\text{{true }}{math.log(A):.2f})")
            st.metric(f"k at {tp} K (95 % interval)", f"{np.median(kp):.3g} s⁻¹",
                      f"[{np.percentile(kp, 2.5):.2g}, {np.percentile(kp, 97.5):.2g}]", delta_color="off")
            st.caption(f"True value: {ktrue:.3g} s⁻¹")
        with c2:
            fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
            ax[0].plot(1000 / T, np.log(k), "o", color=BLUE, label="data")
            ax[0].plot(1000 / Tg, np.log(np.exp(np.c_[np.ones_like(Tg), 1 / Tg] @ th)), color=GREEN, label="fit")
            ax[0].fill_between(1000 / Tg, np.log(lo_b), np.log(hi_b), color=GREEN, alpha=0.2, label="95 % band")
            ax[0].set(xlabel="1000/T [1/K]", ylabel="ln k", title="Arrhenius plot")
            ax[0].legend()
            ax[1].semilogy(Tg, A * np.exp(-Ea / (R_GAS * Tg)), "k--", label="true")
            ax[1].semilogy(Tg, np.exp(np.c_[np.ones_like(Tg), 1 / Tg] @ th), color=GREEN, label="fit")
            ax[1].fill_between(Tg, lo_b, hi_b, color=GREEN, alpha=0.2)
            ax[1].axvspan(tlo, thi, color="#eaf2f8")
            ax[1].axvline(tp, color=RED, ls=":")
            ax[1].set(xlabel="T [K]", ylabel="k [1/s]", title="Band widens outside the measured range")
            ax[1].legend()
            for a in ax:
                a.grid(alpha=0.3, which="both")
            fig.tight_layout()
            show(fig)
    with t2:
        st.markdown("Batch reactor `A → B`, first order: `C_A(t) = C_A0 e^(−kt)`. Fit `k` by **gradient descent** on "
                    "the mean squared error (the same algorithm that trains neural networks).")
        st.latex(r"L(k)=\frac1N\sum(C_{A0}e^{-kt_i}-C_i)^2,\qquad "
                 r"\frac{dL}{dk}=\frac2N\sum(\hat C_i-C_i)(-t_i\hat C_i),\qquad k\leftarrow k-\eta\frac{dL}{dk}")
        c1, c2 = st.columns([1, 1.8])
        with c1:
            kt = st.slider("True k [1/min]", 0.02, 0.5, 0.1, 0.01, key="gd_kt")
            noise = st.slider("Noise on C_A [mol/L]", 0.0, 0.1, 0.02, 0.005, key="gd_noise")
            k0 = st.slider("Initial guess k₀", 0.01, 0.8, 0.5, 0.01, key="gd_k0")
            lr = st.slider("Learning rate η", 0.005, 0.5, 0.05, 0.005, key="gd_lr")
            steps = st.slider("Iterations", 1, 200, 40, key="gd_steps")
        rng = np.random.default_rng(4)
        t = np.linspace(0, 30, 12)
        ca = np.maximum(np.exp(-kt * t) + noise * rng.normal(size=len(t)), 1e-3)
        loss = lambda kk: float(np.mean((np.exp(-kk * t) - ca) ** 2))
        kk, path = k0, [k0]
        for _ in range(steps):
            ch = np.exp(-kk * t)
            kk -= lr * float(np.mean(2 * (ch - ca) * (-t * ch)))
            path.append(kk)
            if not np.isfinite(kk) or abs(kk) > 50:
                break
        k_lin = -np.polyfit(t, np.log(ca), 1)[0]
        with c1:
            st.metric("k from gradient descent", f"{kk:.4f} 1/min", f"true {kt}", delta_color="off")
            st.metric("k from ln C vs t line", f"{k_lin:.4f} 1/min")
            st.metric("Half-life ln2 / k", f"{math.log(2) / kk:.1f} min" if kk > 0 else "–")
        with c2:
            fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
            kg = np.linspace(0, 0.8, 200)
            ax[0].plot(kg, [loss(x) for x in kg], color=BLUE)
            pp = np.array(path)
            ok = np.isfinite(pp) & (np.abs(pp) < 1)
            ax[0].plot(pp[ok], [loss(x) for x in pp[ok]], "o-", color=RED, ms=4)
            ax[0].set(xlabel="k", ylabel="L(k)", title="Loss landscape & GD path")
            ax[1].plot(t, ca, "o", color=BLUE, label="data")
            tf = np.linspace(0, 30, 100)
            ax[1].plot(tf, np.exp(-kt * tf), "k--", label="true")
            if np.isfinite(kk):
                ax[1].plot(tf, np.exp(-kk * tf), color=GREEN, label="fitted")
            ax[1].set(xlabel="t [min]", ylabel="C_A [mol/L]")
            ax[1].legend()
            for a in ax:
                a.grid(alpha=0.3)
            fig.tight_layout()
            show(fig)


# ============================================================ 6 Process control
def fit_fopdt(t, y):
    th_g, ta_g = np.arange(0, 10.01, 0.25), np.arange(1, 40.01, 0.25)
    TH, TA = np.meshgrid(th_g, ta_g, indexing="ij")
    dt = t[None, None, :] - TH[..., None]
    G = np.where(dt > 0, 1 - np.exp(-np.maximum(dt, 0) / TA[..., None]), 0.0)
    K = (G @ y) / np.maximum(np.sum(G * G, axis=2), 1e-12)
    sse = np.sum((y - K[..., None] * G) ** 2, axis=2)
    i, j = np.unravel_index(np.argmin(sse), sse.shape)
    return float(K[i, j]), float(ta_g[j]), float(th_g[i])


def simulate_loop(K, tau, theta, Kc, Ti, Td, t_end=60.0, dt=0.05):
    n, nd = int(t_end / dt), int(round(theta / dt))
    y = integ = yprev = 0.0
    uh, ys, ts = [0.0] * (nd + 1), [], []
    for i in range(n):
        t = i * dt
        e = (1.0 if t >= 1.0 else 0.0) - y
        integ += e * dt
        u = Kc * (e + integ / Ti - Td * (y - yprev) / dt)
        uh.append(u)
        yprev = y
        y += dt * (-y + K * uh[-1 - nd]) / tau
        ys.append(y)
        ts.append(t)
        if abs(y) > 1e3:
            break
    return np.array(ts), np.array(ys)


def page_control():
    st.header("6 · Process control: identify a model from a step test, then tune the PID")
    st.markdown("**AI maths:** system identification = fitting a first-order-plus-dead-time (FOPDT) model "
                "`y = K(1 − e^(−(t−θ)/τ))` to noisy data by least squares; then optimisation-based and rule-based tuning.")
    c1, c2 = st.columns([1, 2])
    with c1:
        K0 = st.slider("True gain K", 0.5, 5.0, 2.0, 0.1, key="pc_k")
        tau0 = st.slider("True time constant τ [min]", 2.0, 20.0, 8.0, 0.5, key="pc_tau")
        th0 = st.slider("True dead time θ [min]", 0.5, 8.0, 2.0, 0.25, key="pc_th")
        noise = st.slider("Sensor noise σ", 0.0, 0.3, 0.05, 0.01, key="pc_noise")
        lam = st.slider("IMC λ (closed-loop time constant) [min]", 0.5, 10.0, 3.0, 0.5, key="pc_lam")
    rng = np.random.default_rng(2)
    t = np.arange(0, 50, 0.5)
    y = np.where(t > th0, K0 * (1 - np.exp(-(t - th0) / tau0)), 0) + noise * rng.normal(size=len(t))
    K, tau, th = fit_fopdt(t, y)
    thc = max(th, 0.25)
    rules = {"IMC (PI)": (tau / (K * (lam + thc)), tau, 0.0),
             "Ziegler–Nichols PI": (0.9 * tau / (K * thc), 3.33 * thc, 0.0),
             "Ziegler–Nichols PID": (1.2 * tau / (K * thc), 2 * thc, 0.5 * thc)}
    with c1:
        st.latex(rf"\hat K={K:.2f},\;\hat\tau={tau:.2f},\;\hat\theta={th:.2f}")
        st.caption(f"true: K={K0}, τ={tau0}, θ={th0}")
        st.dataframe(pd.DataFrame([(n, round(v[0], 3), round(v[1], 2), round(v[2], 2)) for n, v in rules.items()],
                                  columns=["Rule", "Kc", "Ti [min]", "Td [min]"]), hide_index=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].plot(t, y, ".", color=BLUE, label="step-test data")
    ax[0].plot(t, np.where(t > th, K * (1 - np.exp(-(t - th) / tau)), 0), color=GREEN, lw=2, label="fitted FOPDT")
    ax[0].set(xlabel="t [min]", ylabel="y", title="1) Identification")
    ax[0].legend()
    rows = []
    for (name, (Kc, Ti, Td)), col in zip(rules.items(), (GREEN, ORANGE, RED)):
        ts, ys = simulate_loop(K0, tau0, th0, Kc, Ti, Td)
        stable = ys.max() < 50 and len(ys) == int(60 / 0.05)
        ax[1].plot(ts, np.clip(ys, -2, 4), color=col, label=name)
        e = 1 - ys
        outside = np.where(np.abs(e) > 0.02)[0]
        rows.append((name, f"{max(ys.max() - 1, 0) * 100:.1f}" if stable else "unstable",
                     f"{np.sum(np.abs(e[ts >= 1])) * 0.05:.2f}" if stable else "–",
                     f"{ts[outside[-1]] - 1:.1f}" if stable and len(outside) else "–"))
    ax[1].axhline(1, color="k", ls=":")
    ax[1].set(xlabel="t [min]", ylim=(-0.2, 2.2), title="2) Set-point step on the TRUE plant")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    show(fig)
    st.dataframe(pd.DataFrame(rows, columns=["Tuning", "Overshoot [%]", "IAE", "Settling (±2 %) [min]"]), hide_index=True)
    st.caption("Raise the noise: the identified θ and τ drift and aggressive rules (Ziegler–Nichols) degrade first. "
               "IMC with a larger λ is more robust to model error.")


# ============================================================ 7 Process monitoring
VARS = ["Feed flow", "Reactor T", "Reactor P", "Coolant T", "Level", "Product conc."]
MEAN = np.array([100, 350, 5, 300, 50, 0.8])
SCALE = np.array([5, 4, 0.3, 3, 4, 0.05])
LOAD = np.random.default_rng(11).normal(size=(6, 3))


def gen_process(n, seed, shift=0.0, i0=0):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 3))
    if shift:
        Z[i0:, 0] += shift
    return MEAN + SCALE * (0.8 * Z @ LOAD.T + 0.25 * rng.normal(size=(n, 6)))


def first_alarm(flag, i0, run=3):
    for i in range(i0, len(flag) - run + 1):
        if flag[i:i + run].all():
            return i
    return None


def page_monitoring():
    st.header("7 · Process monitoring: PCA-based fault detection")
    st.markdown("**AI maths:** principal component analysis on normal-operation data. Two statistics catch different faults: "
                "**Hotelling T²** (movement *within* the normal correlation structure) and **SPE / Q** "
                "(breaking the correlations, e.g. a sensor fault).")
    st.latex(r"T^2=\sum_a \frac{t_a^2}{\lambda_a},\qquad \text{SPE}=\|\mathbf x-\hat{\mathbf x}\|^2")
    c1, c2, c3, c4 = st.columns(4)
    kind = c1.selectbox("Fault type", ["Sensor drift", "Sensor step bias", "Process disturbance (latent factor)"], key="pm_kind")
    var = c2.selectbox("Faulty sensor", VARS, index=1, key="pm_var", disabled=kind.startswith("Process"))
    mag = c3.slider("Magnitude [σ]", 0.5, 6.0, 3.0, 0.5, key="pm_mag")
    npc = c4.slider("Principal components kept", 1, 5, 3, key="pm_k")
    Xtr = gen_process(500, 1)
    i0, nt = 80, 200
    vi = VARS.index(var)
    if kind.startswith("Process"):
        Xte = gen_process(nt, 2, shift=mag, i0=i0)
    else:
        Xte = gen_process(nt, 2)
        sd_tr = Xtr.std(0)
        ramp = np.linspace(0, 1, nt - i0) if kind == "Sensor drift" else np.ones(nt - i0)
        Xte[i0:, vi] += mag * sd_tr[vi] * ramp
    mu, sd = Xtr.mean(0), Xtr.std(0)
    vals, vecs = np.linalg.eigh(np.cov(((Xtr - mu) / sd).T))
    o = np.argsort(vals)[::-1]
    Pm, lam = vecs[:, o][:, :npc], vals[o][:npc]

    def monitor(X):
        Zs = (X - mu) / sd
        T = Zs @ Pm
        res = Zs - T @ Pm.T
        return np.sum(T ** 2 / lam, 1), np.sum(res ** 2, 1), res

    t2tr, spetr, _ = monitor(Xtr)
    t2lim, spelim = np.percentile(t2tr, 99), np.percentile(spetr, 99)
    t2, spe, res = monitor(Xte)
    d_t2, d_spe = first_alarm(t2 > t2lim, i0), first_alarm(spe > spelim, i0)
    fa = np.mean((t2[:i0] > t2lim) | (spe[:i0] > spelim)) * 100
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, s, lim, nm, d in ((ax[0], t2, t2lim, "Hotelling T²", d_t2), (ax[1], spe, spelim, "SPE (Q)", d_spe)):
        a.plot(s, color=BLUE, lw=1)
        a.axhline(lim, color=RED, ls="--", label="99 % limit")
        a.axvline(i0, color="k", ls=":", label="fault starts")
        if d is not None:
            a.plot(d, s[d], "rv", ms=10, label="detected")
        a.set(title=nm, xlabel="sample")
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    contrib = (res[i0 + 15:i0 + 40] ** 2).mean(0)
    ax[2].bar(VARS, contrib, color=[RED if (i == vi and not kind.startswith("Process")) else BLUE for i in range(6)])
    ax[2].set(title="SPE contribution after detection")
    ax[2].tick_params(axis="x", rotation=40)
    fig.tight_layout()
    show(fig)
    m = st.columns(4)
    m[0].metric("T² detection delay", "missed" if d_t2 is None else f"{d_t2 - i0} samples")
    m[1].metric("SPE detection delay", "missed" if d_spe is None else f"{d_spe - i0} samples")
    m[2].metric("False-alarm rate (pre-fault)", f"{fa:.1f} %")
    m[3].metric("Top SPE contributor", VARS[int(np.argmax(contrib))])
    st.caption("Sensor faults mostly raise SPE; a process disturbance mostly raises T². Keeping too many PCs makes SPE "
               "insensitive; too few causes false alarms. Contribution plots point the operator to the faulty variable.")


# ============================================================ 8 Soft sensor
def gen_column(n, seed, noise):
    rng = np.random.default_rng(seed)
    L = rng.normal(size=n)
    c = np.array([2.0, 2.2, 1.8, 2.1, 1.9, 2.0])
    X = 80 + L[:, None] * c + noise * rng.normal(size=(n, 6))
    return X, 95 + 2 * L + 0.2 * rng.normal(size=n)


def ridge(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def page_softsensor():
    st.header("8 · Soft sensors: inferring distillate purity from tray temperatures")
    st.markdown("Purity is measured rarely (lab or GC) but temperatures are read every second. A regression on tray "
                "temperatures gives a continuous estimate: a **soft sensor**. Neighbouring trays are almost perfectly "
                "correlated, so ordinary least squares becomes unstable. **Ridge regression** fixes this.")
    st.latex(r"\hat{\mathbf w}_{\text{ridge}}=(X^{\top}X+\lambda I)^{-1}X^{\top}\mathbf y")
    c1, c2 = st.columns([1, 2])
    with c1:
        n = st.slider("Training samples (lab analyses)", 8, 200, 20, key="ss_n")
        noise = st.slider("Thermocouple noise [°C]", 0.05, 2.0, 0.6, 0.05, key="ss_noise")
        loglam = st.slider("log₁₀ λ", -4.0, 3.0, 0.5, 0.1, key="ss_lam")
        seed = st.number_input("Seed", 0, 999, 6, key="ss_seed")
    Xtr, ytr = gen_column(n, int(seed), noise)
    Xte, yte = gen_column(2000, 999, noise)
    mu, sd, ym = Xtr.mean(0), Xtr.std(0), ytr.mean()
    Z, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    lams = np.logspace(-4, 3, 60)
    errs = np.array([rmse(yte, Zte @ ridge(Z, ytr - ym, l) + ym) for l in lams])
    w_ols, w_r = ridge(Z, ytr - ym, 1e-9), ridge(Z, ytr - ym, 10 ** loglam)
    e_ols, e_r = rmse(yte, Zte @ w_ols + ym), rmse(yte, Zte @ w_r + ym)
    with c1:
        st.metric("Test RMSE: ordinary least squares", f"{e_ols:.3f} wt %")
        st.metric("Test RMSE: ridge at chosen λ", f"{e_r:.3f} wt %", f"{(e_r / e_ols - 1) * 100:+.0f} %", delta_color="inverse")
        st.metric("Best λ on test curve", f"{lams[int(np.argmin(errs))]:.3g}", f"RMSE {errs.min():.3f}", delta_color="off")
        st.caption("Noise floor of the lab value ≈ 0.20 wt %.")
    with c2:
        fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
        x = np.arange(6)
        ax[0].bar(x - 0.2, w_ols, 0.4, color=RED, label="OLS")
        ax[0].bar(x + 0.2, w_r, 0.4, color=GREEN, label="ridge")
        ax[0].set(xticks=x, xticklabels=[f"T{i + 1}" for i in x], title="Coefficients (standardised inputs)")
        ax[0].legend()
        ax[1].semilogx(lams, errs, color=BLUE)
        ax[1].axvline(10 ** loglam, color=GREEN, ls="--", label="chosen λ")
        ax[1].axhline(0.2, color=GREY, ls=":", label="noise floor")
        ax[1].set(xlabel="λ", ylabel="test RMSE [wt %]", title="Bias–variance trade-off")
        ax[1].legend()
        for a in ax:
            a.grid(alpha=0.3)
        fig.tight_layout()
        show(fig)
    st.caption("OLS coefficients swing between large positive and negative values (they cancel in the sum): small noise "
               "changes the model. Ridge shrinks them to a stable, shared solution. Use fewer samples to see the effect grow.")


# ============================================================ 9 Bayesian optimisation
def yield_b(T, tau):
    k1 = 0.05 * np.exp(-7216 * (1 / T - 1 / 350))
    k2 = 0.01 * np.exp(-10824 * (1 / T - 1 / 350))
    return k1 * tau / ((1 + k1 * tau) * (1 + k2 * tau))


def rbf(a, b, ls):
    return np.exp(-0.5 * ((a[:, None] - b[None, :]) / ls) ** 2)


def gp_post(xs, ys, xg, ls, noise):
    ym, ysd = ys.mean(), ys.std() + 1e-9
    K = rbf(xs, xs, ls) + ((noise / ysd) ** 2 + 1e-6) * np.eye(len(xs))
    Ks = rbf(xg, xs, ls)
    mu = Ks @ np.linalg.solve(K, (ys - ym) / ysd)
    var = 1 - np.sum(Ks * np.linalg.solve(K, Ks.T).T, axis=1)
    return mu * ysd + ym, np.sqrt(np.maximum(var, 1e-12)) * ysd


def page_bayesopt():
    st.header("9 · Process optimisation: Bayesian optimisation with a Gaussian process")
    st.markdown("CSTR with consecutive reactions `A → B → C`; the desired product B is lost at high temperature. "
                "Each experiment is **expensive**. A **Gaussian process** models the unknown yield curve with "
                "uncertainty, and **Expected Improvement (EI)** chooses the next experiment: the basis of "
                "'self-driving labs'.")
    st.latex(r"EI(x)=(\mu-f^*-\xi)\Phi(z)+\sigma\varphi(z),\qquad z=\frac{\mu-f^*-\xi}{\sigma}")
    c1, c2, c3, c4, c5 = st.columns(5)
    tau = c1.slider("Residence time τ [min]", 5, 60, 20, key="bo_tau")
    noise = c2.slider("Measurement noise σ", 0.0, 0.04, 0.01, 0.002, key="bo_noise", format="%.3f")
    ls = c3.slider("GP length-scale", 0.05, 0.6, 0.15, 0.01, key="bo_ls")
    xi = c4.slider("Exploration ξ", 0.0, 0.1, 0.01, 0.005, key="bo_xi", format="%.3f")
    nexp = c5.slider("Experiments performed", 3, 20, 7, key="bo_n")
    Tg = np.linspace(300, 420, 241)
    xg = (Tg - 300) / 120
    truth = yield_b(Tg, tau)
    rng = np.random.default_rng(3)
    xs = np.array([0.15, 0.5, 0.85])
    ys = yield_b(300 + 120 * xs, tau) + noise * rng.normal(size=3)
    while True:
        mu, sd = gp_post(xs, ys, xg, ls, noise)
        z = (mu - ys.max() - xi) / np.maximum(sd, 1e-12)
        ei = (mu - ys.max() - xi) * phi_cdf(z) + sd * np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
        ei[np.min(np.abs(xg[:, None] - xs[None, :]), axis=1) < 0.004] = 0
        if len(xs) >= nexp:
            break
        j = int(np.argmax(ei))
        xs = np.append(xs, xg[j])
        ys = np.append(ys, yield_b(Tg[j], tau) + noise * rng.normal())
    best_so_far = np.maximum.accumulate(ys)
    rs = yield_b(300 + 120 * np.random.default_rng(9).uniform(size=nexp), tau)
    opt_i = int(np.argmax(truth))
    nxt = Tg[int(np.argmax(ei))]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(Tg, truth, "k--", label="true yield")
    ax[0].plot(Tg, mu, color=BLUE, label="GP mean")
    ax[0].fill_between(Tg, mu - 2 * sd, mu + 2 * sd, color=BLUE, alpha=0.2, label="±2σ")
    ax[0].plot(300 + 120 * xs, ys, "ro")
    for i, (x_, y_) in enumerate(zip(xs, ys)):
        ax[0].text(300 + 120 * x_, y_ + 0.012, str(i + 1), fontsize=8, ha="center")
    ax[0].axvline(nxt, color=GREEN, ls=":", label="next experiment")
    ax[0].set(xlabel="T [K]", ylabel="yield of B", title="Gaussian-process model")
    ax[0].legend(fontsize=8)
    ax[1].fill_between(Tg, ei, color=GREEN, alpha=0.5)
    ax[1].set(xlabel="T [K]", title="Expected improvement")
    ax[2].plot(range(1, nexp + 1), best_so_far, "o-", color=BLUE, label="Bayesian optimisation")
    ax[2].plot(range(1, nexp + 1), np.maximum.accumulate(rs), "s--", color=ORANGE, label="random search")
    ax[2].axhline(truth.max(), color="k", ls=":", label="true optimum")
    ax[2].set(xlabel="experiment #", ylabel="best yield so far")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    show(fig)
    m = st.columns(3)
    m[0].metric("Best found", f"{ys.max():.3f} at {300 + 120 * xs[int(np.argmax(ys))]:.0f} K")
    m[1].metric("True optimum", f"{truth[opt_i]:.3f} at {Tg[opt_i]:.0f} K")
    m[2].metric("Suggested next T", f"{nxt:.0f} K")
    st.caption("Increase the noise or shrink the length-scale and watch the GP's uncertainty drive exploration. "
               "Real applications add constraints (safety limits, cost) and several variables (T, τ, feed ratio).")


# ============================================================ 10 Process safety
def gen_runaway(n, seed):
    rng = np.random.default_rng(seed)
    dT, cr = rng.uniform(20, 300, n), rng.uniform(0.3, 2.0, n)
    y = (rng.random(n) < sigmoid(0.035 * (dT - 130) - 7 * (cr - 0.95))).astype(float)
    return np.c_[dT, cr], y


def fit_logistic(X, y, iters=25, l2=1e-3):
    Xb, w = np.c_[np.ones(len(X)), X], np.zeros(X.shape[1] + 1)
    for _ in range(iters):
        p = sigmoid(Xb @ w)
        H = Xb.T @ (Xb * (p * (1 - p) + 1e-9)[:, None]) + l2 * np.eye(len(w))
        w = w - np.linalg.solve(H, Xb.T @ (p - y) + l2 * w)
    return w


def page_safety():
    st.header("10 · Process safety: runaway-reaction risk classifier")
    st.markdown("From screening-calorimetry style data, classify batch recipes as *runaway* or *safe* using the adiabatic "
                "temperature rise ΔT_ad and the cooling-capacity ratio. **AI maths:** logistic regression fitted by "
                "Newton's method (IRLS), probabilities, and threshold selection with **asymmetric costs**.")
    st.latex(r"P(\text{runaway})=\sigma(w_0+w_1x_1+w_2x_2),\qquad \mathbf w\leftarrow\mathbf w-(X^{\top}WX)^{-1}X^{\top}(\mathbf p-\mathbf y)")
    c1, c2 = st.columns([1, 2])
    with c1:
        n = st.slider("Training experiments", 30, 1000, 200, key="sf_n")
        thr = st.slider("Alarm threshold on P(runaway)", 0.02, 0.98, 0.5, 0.01, key="sf_thr")
        cost = st.slider("Cost of a missed runaway ÷ cost of a false alarm", 1, 500, 50, key="sf_cost")
        dT_in = st.slider("New recipe: ΔT_ad [K]", 20, 300, 160, key="sf_dt")
        cr_in = st.slider("New recipe: cooling ratio", 0.3, 2.0, 0.9, 0.05, key="sf_cr")
    Xtr, ytr = gen_runaway(n, 1)
    Xte, yte = gen_runaway(1000, 2)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    w = fit_logistic((Xtr - mu) / sd, ytr)
    prob = lambda X: sigmoid(np.c_[np.ones(len(X)), (X - mu) / sd] @ w)
    pte = prob(Xte)
    ths = np.linspace(0.01, 0.99, 99)
    costs = [np.sum((pte < t_) & (yte == 1)) * cost + np.sum((pte >= t_) & (yte == 0)) for t_ in ths]
    pred = pte >= thr
    tp_, fn_ = int(np.sum(pred & (yte == 1))), int(np.sum(~pred & (yte == 1)))
    fp_, tn_ = int(np.sum(pred & (yte == 0))), int(np.sum(~pred & (yte == 0)))
    prec, rec = tp_ / max(tp_ + fp_, 1), tp_ / max(tp_ + fn_, 1)
    pnew = float(prob(np.array([[dT_in, cr_in]]))[0])
    with c1:
        st.metric("P(runaway) for the new recipe", f"{pnew * 100:.1f} %", "ALARM" if pnew >= thr else "no alarm",
                  delta_color="inverse" if pnew >= thr else "normal")
        st.dataframe(pd.DataFrame({"": ["Actual runaway", "Actual safe"], "Alarm": [tp_, fp_], "No alarm": [fn_, tn_]}),
                     hide_index=True)
        st.write(f"Recall (runaways caught): **{rec * 100:.1f} %** · Precision: **{prec * 100:.1f} %**")
        st.metric("Cost-optimal threshold", f"{ths[int(np.argmin(costs))]:.2f}", f"at {cost}× miss cost", delta_color="off")
    with c2:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
        g1, g2 = np.meshgrid(np.linspace(20, 300, 120), np.linspace(0.3, 2.0, 120))
        pg = prob(np.c_[g1.ravel(), g2.ravel()]).reshape(g1.shape)
        ax[0].contourf(g1, g2, pg, levels=20, cmap="RdYlGn_r", alpha=0.7)
        ax[0].contour(g1, g2, pg, levels=[thr], colors="k", linewidths=2)
        ax[0].scatter(Xte[:300, 0], Xte[:300, 1], c=yte[:300], cmap="coolwarm", edgecolor="k", s=14)
        ax[0].plot(dT_in, cr_in, "*", color="k", ms=18, mfc="yellow")
        ax[0].set(xlabel="ΔT_ad [K]", ylabel="cooling ratio", title="Risk map (black line = alarm threshold)")
        ax[1].plot(ths, costs, color=BLUE)
        ax[1].axvline(thr, color=RED, ls="--", label="chosen")
        ax[1].set(xlabel="threshold", ylabel="total cost (test set)", title="Cost vs. threshold")
        ax[1].legend()
        ax[1].grid(alpha=0.3)
        fig.tight_layout()
        show(fig)
    st.caption("When a missed runaway costs 50–500× a false alarm, the optimal threshold falls well below 0.5: "
               "a model is only useful together with a decision rule that reflects consequences. "
               "(Synthetic data: use real calorimetry and a HAZOP/LOPA study for actual decisions.)")


# ============================================================ Navigation
PAGES = {"🏠 Home": page_home, "1 · Thermodynamics": page_thermo, "2 · Fluid mechanics": page_fluids,
         "3 · Heat transfer": page_heat, "4 · Mass transfer": page_adsorption,
         "5 · Reaction engineering": page_kinetics, "6 · Process control": page_control,
         "7 · Process monitoring": page_monitoring, "8 · Soft sensors": page_softsensor,
         "9 · Optimisation": page_bayesopt, "10 · Process safety": page_safety}
st.sidebar.title("⚗️ ChemE AI Lab")
choice = st.sidebar.radio("Subject", list(PAGES))
st.sidebar.caption("Synthetic data from known physics, for learning. Not for design decisions.")
PAGES[choice]()
