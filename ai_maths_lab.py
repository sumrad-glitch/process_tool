"""
AI Maths Lab – learn the mathematics behind AI with interactive examples
========================================================================
Linear algebra · calculus · probability · neurons · backpropagation · attention

Run (Windows Command Prompt):
    py -m pip install streamlit numpy pandas matplotlib
    py -m streamlit run ai_maths_lab.py
"""
import math
import zlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AI Maths Lab", page_icon="🧮", layout="wide")
BLUE, RED, GREEN, ORANGE = "#1e5aa8", "#c0392b", "#27ae60", "#e67e22"


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def softmax(z, axis=-1):
    z = z - np.max(z, axis=axis, keepdims=True)          # subtract max for numerical stability
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def cos_sim(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na * nb > 0 else 0.0


def fv(v, n=2):
    return "(" + ", ".join(f"{x:.{n}f}" for x in v) + ")"


# ============================================================ Home
def page_home():
    st.title("🧮 AI Maths Lab")
    st.markdown("Learn the mathematics behind AI by **moving sliders and watching the numbers change**. "
                "Every module has a short idea, an interactive demo and the full calculation worked out.")
    st.table(pd.DataFrame({
        "Module": ["1 Vectors", "2 Matrices", "3 Gradient descent", "4 Neuron", "5 Softmax & loss",
                   "6 Backprop & training", "7 Attention", "8 Probability", "9 PCA"],
        "Maths": ["Linear algebra", "Linear algebra", "Calculus", "Algebra + geometry", "Probability + calculus",
                  "Chain rule", "Linear algebra + softmax", "Bayes, likelihood", "Eigenvectors, covariance"],
        "Where it appears in AI": [
            "Embeddings, cosine similarity, search", "Every neural network layer",
            "How models learn (optimisers)", "Building block of deep nets",
            "Classification outputs, LLM next-token probabilities", "How gradients reach every weight",
            "Transformers / LLMs", "Spam filters, MLE, training objectives",
            "Dimensionality reduction, compression"]}))
    st.info("**Suggested path:** 1 → 2 → 3 → 4 → 5 → 6 → 7, then 8 and 9. "
            "Finish with the **Quiz** to test yourself.")
    with st.expander("📖 Mini glossary"):
        for t, d in {
            "Vector": "An ordered list of numbers: a point or arrow in space (e.g. a word embedding).",
            "Dot product": "Multiply matching entries and add. Large when vectors point the same way.",
            "Gradient": "Vector of partial derivatives: the direction of steepest increase of a function.",
            "Learning rate (η)": "Step size used when moving against the gradient.",
            "Logit": "Raw (unnormalised) score a model outputs before softmax.",
            "Loss": "A number measuring how wrong the model is; training minimises it.",
            "Backpropagation": "Chain rule applied layer by layer to get every weight's gradient.",
            "Likelihood": "Probability of the observed data given the model's parameters."}.items():
            st.markdown(f"**{t}**: {d}")


# ============================================================ 1 Vectors
EMB = {"king": (0.9, 0.8), "queen": (0.9, -0.8), "man": (0.1, 0.8), "woman": (0.1, -0.8),
       "prince": (0.6, 0.7), "princess": (0.6, -0.7), "apple": (-0.8, 0.1), "banana": (-0.7, 0.3),
       "car": (-0.3, -0.6)}


def page_vectors():
    st.header("1 · Vectors, dot product & cosine similarity")
    st.markdown("Text, images and users become **vectors** in AI. The **dot product** measures how aligned two "
                "vectors are, and **cosine similarity** (the angle between them) is how search engines and "
                "recommenders compare embeddings.")
    t1, t2 = st.tabs(["Dot product & angle", "Word-embedding analogy"])
    with t1:
        c1, c2 = st.columns([1, 1.3])
        with c1:
            a1 = st.slider("a₁", -5.0, 5.0, 3.0, 0.1)
            a2 = st.slider("a₂", -5.0, 5.0, 1.0, 0.1)
            b1 = st.slider("b₁", -5.0, 5.0, 2.0, 0.1)
            b2 = st.slider("b₂", -5.0, 5.0, 3.0, 0.1)
            a, b = np.array([a1, a2]), np.array([b1, b2])
            dot, na, nb = a @ b, np.linalg.norm(a), np.linalg.norm(b)
            cs = cos_sim(a, b)
            ang = math.degrees(math.acos(max(-1.0, min(1.0, cs))))
            st.latex(rf"\mathbf a\cdot\mathbf b=({a1:.1f})({b1:.1f})+({a2:.1f})({b2:.1f})={dot:.2f}")
            st.latex(rf"\|\mathbf a\|=\sqrt{{{a1:.1f}^2+{a2:.1f}^2}}={na:.2f},\quad "
                     rf"\|\mathbf b\|={nb:.2f}")
            st.latex(rf"\cos\theta=\frac{{\mathbf a\cdot\mathbf b}}{{\|\mathbf a\|\|\mathbf b\|}}"
                     rf"=\frac{{{dot:.2f}}}{{{na:.2f}\times{nb:.2f}}}={cs:.3f}\;\Rightarrow\;\theta={ang:.1f}^\circ")
            if cs > 0.9:
                st.success("Almost the same direction: very similar.")
            elif cs > 0.3:
                st.info("Somewhat similar.")
            elif cs > -0.3:
                st.warning("Nearly perpendicular: unrelated (dot product ≈ 0).")
            else:
                st.error("Pointing in opposite directions: dissimilar.")
        with c2:
            fig, ax = plt.subplots(figsize=(5.5, 5))
            for v, col, nm in ((a, BLUE, "a"), (b, RED, "b")):
                ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=col, lw=2.5))
                ax.text(v[0] * 1.05, v[1] * 1.05, nm, color=col, fontsize=13, fontweight="bold")
            if nb > 0:
                pr = (dot / nb ** 2) * b
                ax.plot([a1, pr[0]], [a2, pr[1]], ":", color="gray")
                ax.plot(*pr, "o", color=GREEN)
                ax.text(pr[0], pr[1] - 0.4, "projection of a on b", fontsize=8, color=GREEN)
            ax.set(xlim=(-6, 6), ylim=(-6, 6), aspect="equal")
            ax.axhline(0, color="k", lw=0.5)
            ax.axvline(0, color="k", lw=0.5)
            ax.grid(alpha=0.3)
            show(fig)
    with t2:
        st.markdown("A toy 2-D embedding: dimension 1 ≈ *royalty*, dimension 2 ≈ *maleness*. "
                    "Famous analogy: **king − man + woman ≈ queen**.")
        words = list(EMB)
        c1, c2, c3 = st.columns(3)
        wa = c1.selectbox("A", words, index=words.index("king"))
        wb = c2.selectbox("− B", words, index=words.index("man"))
        wc = c3.selectbox("+ C", words, index=words.index("woman"))
        r = np.array(EMB[wa]) - np.array(EMB[wb]) + np.array(EMB[wc])
        st.latex(rf"\text{{{wa}}}-\text{{{wb}}}+\text{{{wc}}}={fv(EMB[wa])}-{fv(EMB[wb])}+{fv(EMB[wc])}={fv(r)}")
        sims = sorted(((w, cos_sim(r, np.array(v))) for w, v in EMB.items() if w not in (wa, wb, wc)),
                      key=lambda t: -t[1])
        cA, cB = st.columns([1, 1.2])
        cA.dataframe(pd.DataFrame(sims, columns=["Word", "Cosine similarity"]).round(3), hide_index=True)
        cA.success(f"Closest word: **{sims[0][0]}**")
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        for w, v in EMB.items():
            ax.plot(*v, "o", color=BLUE)
            ax.text(v[0] + 0.03, v[1] + 0.03, w, fontsize=9)
        ax.plot(*r, "*", color=RED, ms=16)
        ax.text(r[0] + 0.03, r[1] - 0.12, "result", color=RED, fontsize=9)
        ax.set(xlabel="royalty", ylabel="maleness")
        ax.grid(alpha=0.3)
        with cB:
            show(fig)


# ============================================================ 2 Matrices
PRESETS = {"Identity": (1, 0, 0, 1), "Rotate 30°": (0.87, -0.5, 0.5, 0.87), "Stretch x2, squash y": (2, 0, 0, 0.5),
           "Shear": (1, 1, 0, 1), "Reflect over x-axis": (1, 0, 0, -1), "Singular (collapses a dimension)": (1, 2, 0.5, 1)}
for k_, v_ in zip(("m_a", "m_b", "m_c", "m_d"), (1.0, 0.0, 0.0, 1.0)):
    st.session_state.setdefault(k_, v_)


def set_preset():
    for k, v in zip(("m_a", "m_b", "m_c", "m_d"), PRESETS[st.session_state["m_preset"]]):
        st.session_state[k] = float(v)


def page_matrices():
    st.header("2 · Matrices as transformations")
    st.markdown("A neural-network layer is `y = W x + b`: the matrix **W stretches, rotates and shears space**. "
                "Watch the grid move. Columns of the matrix are where the basis vectors **î** and **ĵ** land.")
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.selectbox("Preset", list(PRESETS), key="m_preset", on_change=set_preset)
        a = st.slider("a (top-left)", -3.0, 3.0, step=0.05, key="m_a")
        b = st.slider("b (top-right)", -3.0, 3.0, step=0.05, key="m_b")
        c = st.slider("c (bottom-left)", -3.0, 3.0, step=0.05, key="m_c")
        d = st.slider("d (bottom-right)", -3.0, 3.0, step=0.05, key="m_d")
        A = np.array([[a, b], [c, d]])
        det, tr = np.linalg.det(A), np.trace(A)
        vals, vecs = np.linalg.eig(A)
        st.latex(rf"\det A=ad-bc=({a:.2f})({d:.2f})-({b:.2f})({c:.2f})={det:.3f}")
        st.caption("|det| = how much areas are scaled. Negative = flipped. Zero = squashed flat (information lost).")
        if np.all(np.abs(vals.imag) < 1e-9):
            st.latex(rf"\lambda_1={vals[0].real:.3f},\;\lambda_2={vals[1].real:.3f}\quad(\text{{trace}}={tr:.2f})")
        else:
            st.latex(rf"\lambda={vals[0].real:.3f}\pm{abs(vals[0].imag):.3f}i\;(\text{{rotation, no real eigenvectors}})")
        st.markdown("**Apply to a vector x**")
        x1 = st.slider("x₁", -3.0, 3.0, 1.0, 0.1)
        x2 = st.slider("x₂", -3.0, 3.0, 1.0, 0.1)
        y = A @ np.array([x1, x2])
        st.latex(rf"A\mathbf x=\begin{{bmatrix}}{a:.2f}&{b:.2f}\\{c:.2f}&{d:.2f}\end{{bmatrix}}"
                 rf"\begin{{bmatrix}}{x1:.1f}\\{x2:.1f}\end{{bmatrix}}="
                 rf"\begin{{bmatrix}}{y[0]:.2f}\\{y[1]:.2f}\end{{bmatrix}}")
    with c2:
        fig, ax = plt.subplots(figsize=(6.2, 6.2))
        ts = np.linspace(-3, 3, 60)
        for k in range(-3, 4):
            hl = np.vstack([ts, np.full_like(ts, k)])
            vl = np.vstack([np.full_like(ts, k), ts])
            ax.plot(*hl, color="#ddd", lw=0.8)
            ax.plot(*vl, color="#ddd", lw=0.8)
            ax.plot(*(A @ hl), color=BLUE, lw=0.9, alpha=0.8)
            ax.plot(*(A @ vl), color=BLUE, lw=0.9, alpha=0.8)
        ax.fill(*(A @ np.array([[0, 1, 1, 0], [0, 0, 1, 1]])), color=ORANGE, alpha=0.45)
        for col, vec, nm in ((RED, A[:, 0], "A·î"), (GREEN, A[:, 1], "A·ĵ")):
            ax.annotate("", xy=vec, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=col, lw=2.5))
            ax.text(vec[0], vec[1], " " + nm, color=col, fontsize=11)
        ax.plot(*y, "k*", ms=14)
        if np.all(np.abs(vals.imag) < 1e-9):
            for i in range(2):
                v = vecs[:, i].real
                ax.plot([-9 * v[0], 9 * v[0]], [-9 * v[1], 9 * v[1]], "--", color="purple", lw=1)
        ax.set(xlim=(-8, 8), ylim=(-8, 8), aspect="equal", title="Blue: transformed grid · orange: unit square · "
               "★ = Ax · purple dashed: eigenvectors")
        ax.title.set_fontsize(8)
        show(fig)


# ============================================================ 3 Gradient descent
FUNCS = {
    "Elongated bowl: f = x² + 5y²": dict(
        f=lambda x, y: x ** 2 + 5 * y ** 2, g=lambda x, y: (2 * x, 10 * y),
        box=(-4, 4, -4, 4), start=(3.0, 3.0), lr=0.15),
    "Himmelblau (4 minima)": dict(
        f=lambda x, y: (x ** 2 + y - 11) ** 2 + (x + y ** 2 - 7) ** 2,
        g=lambda x, y: (4 * x * (x ** 2 + y - 11) + 2 * (x + y ** 2 - 7),
                        2 * (x ** 2 + y - 11) + 4 * y * (x + y ** 2 - 7)),
        box=(-6, 6, -6, 6), start=(0.0, 0.0), lr=0.01),
    "Rosenbrock valley": dict(
        f=lambda x, y: (1 - x) ** 2 + 100 * (y - x ** 2) ** 2,
        g=lambda x, y: (-2 * (1 - x) - 400 * x * (y - x ** 2), 200 * (y - x ** 2)),
        box=(-2, 2, -1, 3), start=(-1.5, 1.5), lr=0.001)}


def page_gradient():
    st.header("3 · Gradient descent: how models learn")
    st.markdown("To minimise a loss `f`, repeatedly step **against the gradient**:")
    st.latex(r"\theta_{t+1}=\theta_t-\eta\,\nabla f(\theta_t)\qquad\text{(with momentum: } v\leftarrow\beta v+\nabla f,\;"
             r"\theta\leftarrow\theta-\eta v)")
    name = st.selectbox("Loss landscape", list(FUNCS))
    F = FUNCS[name]
    x0, x1, y0, y1 = F["box"]
    c1, c2 = st.columns([1, 1.5])
    with c1:
        sx = st.slider("Start x", float(x0), float(x1), F["start"][0], 0.1, key=f"sx_{name}")
        sy = st.slider("Start y", float(y0), float(y1), F["start"][1], 0.1, key=f"sy_{name}")
        lr = st.slider("Learning rate η", 0.0005, 0.5, F["lr"], 0.0005, format="%.4f", key=f"lr_{name}")
        beta = st.slider("Momentum β", 0.0, 0.99, 0.0, 0.01)
        steps = st.slider("Steps", 1, 3000, 100)
    x, y, vx, vy = sx, sy, 0.0, 0.0
    path, losses, rows, diverged = [(x, y)], [F["f"](x, y)], [], False
    for t in range(steps):
        gx, gy = F["g"](x, y)
        xo, yo = x, y
        vx, vy = beta * vx + gx, beta * vy + gy
        x, y = x - lr * vx, y - lr * vy
        if not (np.isfinite(x) and np.isfinite(y)) or abs(x) > 1e4 or abs(y) > 1e4:
            diverged = True
            break
        path.append((x, y))
        losses.append(F["f"](x, y))
        if t < 6:
            rows.append((t + 1, xo, yo, gx, gy, x, y, losses[-1]))
    P = np.array(path)
    with c1:
        if diverged:
            st.error("💥 Diverged! The learning rate is too large: steps overshoot and the loss explodes.")
        else:
            st.metric("Final loss", f"{losses[-1]:.5g}", f"start {losses[0]:.4g}", delta_color="off")
        if rows:
            r = rows[0]
            st.latex(rf"x_1={r[1]:.3f}-{lr:g}\times({r[3]:.3f})={r[5]:.3f},\quad "
                     rf"y_1={r[2]:.3f}-{lr:g}\times({r[4]:.3f})={r[6]:.3f}")
    with c2:
        gx_, gy_ = np.meshgrid(np.linspace(x0, x1, 200), np.linspace(y0, y1, 200))
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"width_ratios": [1.3, 1]})
        ax[0].contourf(gx_, gy_, np.log10(F["f"](gx_, gy_) + 1), levels=28, cmap="viridis", alpha=0.85)
        ax[0].plot(P[:, 0], P[:, 1], ".-", color="white", lw=1, ms=3)
        ax[0].plot(*P[0], "o", color=GREEN, ms=9)
        ax[0].plot(*P[-1], "o", color=RED, ms=9)
        ax[0].set(xlim=(x0, x1), ylim=(y0, y1), title="Path (green = start, red = end)")
        ax[1].semilogy(np.maximum(losses, 1e-12), color=BLUE)
        ax[1].set(xlabel="step", ylabel="loss (log)", title="Loss curve")
        ax[1].grid(alpha=0.3)
        fig.tight_layout()
        show(fig)
    if rows:
        st.markdown("**First steps, calculated**")
        st.dataframe(pd.DataFrame(rows, columns=["step", "x", "y", "∂f/∂x", "∂f/∂y", "x new", "y new", "f"]).round(4),
                     hide_index=True)
    st.caption("Try: bowl with η = 0.2+ (diverges) · Himmelblau from different starts (different minima) · "
               "Rosenbrock with 3000 steps and β = 0.9.")


# ============================================================ 4 Neuron
ACTS = {
    "Sigmoid": (lambda z: 1 / (1 + np.exp(-z)), r"\sigma(z)=\dfrac{1}{1+e^{-z}}"),
    "Tanh": (np.tanh, r"\tanh(z)=\dfrac{e^{z}-e^{-z}}{e^{z}+e^{-z}}"),
    "ReLU": (lambda z: np.maximum(0, z), r"\max(0,z)"),
    "Leaky ReLU": (lambda z: np.where(z > 0, z, 0.1 * z), r"\max(0.1z,\;z)"),
    "GELU": (lambda z: 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3))),
             r"\approx 0.5z\left(1+\tanh\!\big(\sqrt{2/\pi}\,(z+0.044715z^3)\big)\right)"),
    "Step": (lambda z: (z > 0).astype(float), r"\mathbb{1}[z>0]")}
GATES = {"AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1], "NAND": [1, 1, 1, 0], "XOR": [0, 1, 1, 0]}
GATE_PRESETS = {"Custom": None, "AND gate": (1.0, 1.0, -1.5), "OR gate": (1.0, 1.0, -0.5),
                "NAND gate": (-1.0, -1.0, 1.5), "Try XOR (impossible!)": (1.0, -1.0, 0.0)}
for k_, v_ in (("n_w1", 1.0), ("n_w2", 1.0), ("n_b", -1.5)):
    st.session_state.setdefault(k_, v_)


def set_gate():
    p = GATE_PRESETS[st.session_state["n_preset"]]
    if p:
        for k, v in zip(("n_w1", "n_w2", "n_b"), p):
            st.session_state[k] = v


def page_neuron():
    st.header("4 · A single artificial neuron")
    st.latex(r"z=w_1x_1+w_2x_2+b,\qquad a=f(z)")
    st.markdown("The weights define a **line** `z = 0` that splits the input plane in two. "
                "The activation function `f` decides how the output changes across that line.")
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.selectbox("Preset", list(GATE_PRESETS), key="n_preset", on_change=set_gate)
        w1 = st.slider("w₁", -3.0, 3.0, step=0.1, key="n_w1")
        w2 = st.slider("w₂", -3.0, 3.0, step=0.1, key="n_w2")
        b = st.slider("bias b", -3.0, 3.0, step=0.1, key="n_b")
        x1 = st.slider("input x₁", -2.0, 2.0, 1.0, 0.1)
        x2 = st.slider("input x₂", -2.0, 2.0, 0.0, 0.1)
        act = st.selectbox("Activation", list(ACTS))
        f = ACTS[act][0]
        z = w1 * x1 + w2 * x2 + b
        a = float(f(np.array([z]))[0])
        h = 1e-5
        da = float((f(np.array([z + h])) - f(np.array([z - h])))[0] / (2 * h))
        st.latex(rf"z=({w1:.1f})({x1:.1f})+({w2:.1f})({x2:.1f})+({b:.1f})={z:.3f}")
        st.latex(rf"a=f(z)={a:.4f}\qquad f'(z)={da:.4f}")
        st.latex(ACTS[act][1])
        st.markdown("**Which logic gates does this neuron implement?** (class = 1 when z > 0)")
        pts = [(0, 0), (0, 1), (1, 0), (1, 1)]
        out = [int(w1 * p + w2 * q + b > 0) for p, q in pts]
        tt = pd.DataFrame({"x₁": [p for p, _ in pts], "x₂": [q for _, q in pts], "z": [w1 * p + w2 * q + b for p, q in pts],
                           "output": out})
        st.dataframe(tt.round(2), hide_index=True)
        ok = [g for g, t in GATES.items() if t == out]
        if ok:
            st.success("✓ Implements: " + ", ".join(ok))
        else:
            st.warning("Matches none of AND / OR / NAND / XOR.")
    with c2:
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"width_ratios": [1.1, 1]})
        g1, g2 = np.meshgrid(np.linspace(-2, 2, 120), np.linspace(-2, 2, 120))
        zz = w1 * g1 + w2 * g2 + b
        im = ax[0].contourf(g1, g2, f(zz), levels=25, cmap="RdBu_r", alpha=0.85)
        ax[0].contour(g1, g2, zz, levels=[0], colors="k", linewidths=2)
        for (p, q), o in zip(pts, out):
            ax[0].plot(p, q, "o", ms=12, mfc="white" if o == 0 else "black", mec="k")
        ax[0].plot(x1, x2, "*", color=GREEN, ms=16)
        ax[0].set(title="Output over input plane (black line: z = 0)", xlabel="x₁", ylabel="x₂", aspect="equal")
        ax[0].title.set_fontsize(9)
        zs = np.linspace(-5, 5, 300)
        ax[1].plot(zs, f(zs), color=BLUE, label="f(z)")
        ax[1].plot(zs, (f(zs + h) - f(zs - h)) / (2 * h), "--", color=ORANGE, label="f'(z)")
        ax[1].plot(z, a, "o", color=RED, ms=9)
        ax[1].axhline(0, color="gray", lw=0.5)
        ax[1].set(xlabel="z", title=act)
        ax[1].legend()
        ax[1].grid(alpha=0.3)
        fig.tight_layout()
        show(fig)
    st.info("A single neuron draws **one straight line**, so it can't do XOR. That limitation motivates "
            "hidden layers: see module 6, 'Train a mini network'.")


# ============================================================ 5 Softmax & cross-entropy
def page_softmax():
    st.header("5 · Softmax & cross-entropy loss")
    st.markdown("Classifiers (and LLMs choosing the next word) output **logits**. Softmax turns them into probabilities; "
                "cross-entropy measures how much probability the model gave to the right answer.")
    st.latex(r"p_i=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}\qquad L=-\ln p_{\text{true}}")
    classes = ["Cat", "Dog", "Bird", "Fish"]
    c1, c2 = st.columns([1, 1.3])
    with c1:
        z = np.array([st.slider(f"logit · {c}", -6.0, 6.0, v, 0.1) for c, v in zip(classes, (2.0, 1.0, 0.1, -1.0))])
        T = st.slider("Temperature T", 0.1, 5.0, 1.0, 0.05)
        true = st.selectbox("True class", classes)
    ti = classes.index(true)
    zt = z / T
    e = np.exp(zt - zt.max())
    p = e / e.sum()
    loss = -math.log(max(p[ti], 1e-12))
    ent = -float(np.sum(p * np.log(np.maximum(p, 1e-12))))
    with c1:
        st.dataframe(pd.DataFrame({"class": classes, "logit z": z, "z / T": zt, "e^(z/T − max)": e,
                                   "probability": p}).round(4), hide_index=True)
        st.latex(rf"L=-\ln p_{{y}}=-\ln({p[ti]:.4f})={loss:.4f}")
        st.latex(rf"H(p)=-\sum p_i\ln p_i={ent:.4f}\;\text{{(max }}\ln 4={math.log(4):.3f}\text{{)}}")
        st.markdown("**Gradient of the loss w.r.t. logits (T = 1):** `p − y` → "
                    + fv(softmax(z) - np.eye(4)[ti], 3))
    with c2:
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].bar(classes, p, color=[GREEN if i == ti else BLUE for i in range(4)])
        ax[0].set(ylim=(0, 1), ylabel="probability", title="Softmax output (green = true class)")
        for i, v in enumerate(p):
            ax[0].text(i, v + 0.02, f"{v:.2f}", ha="center")
        pp = np.linspace(0.01, 1, 200)
        ax[1].plot(pp, -np.log(pp), color=RED)
        ax[1].plot(p[ti], loss, "ko", ms=9)
        ax[1].set(xlabel="probability of true class", ylabel="loss  −ln p", title="Cross-entropy", ylim=(0, 5))
        ax[1].grid(alpha=0.3)
        fig.tight_layout()
        show(fig)
    st.caption("Low T → sharper (confident) distribution; high T → flatter, more random. This is the 'temperature' "
               "setting of LLMs. Being confidently wrong is punished heavily: loss → ∞ as p → 0.")


# ============================================================ 6 Backprop & training
PN = ["w11", "w12", "w21", "w22", "b1", "b2", "v1", "v2", "c"]
PD = [0.4, -0.2, 0.3, 0.5, 0.1, -0.1, 0.6, -0.4, 0.2]


def fwd(p, x, y):
    W1, b1, v, c = p[:4].reshape(2, 2), p[4:6], p[6:8], p[8]
    z1 = W1 @ x + b1
    h = sigmoid(z1)
    z2 = v @ h + c
    yh = sigmoid(z2)
    return 0.5 * (yh - y) ** 2, z1, h, z2, yh


def backward(p, x, y):
    _, z1, h, z2, yh = fwd(p, x, y)
    v = p[6:8]
    d2 = (yh - y) * yh * (1 - yh)
    d1 = d2 * v * h * (1 - h)
    return np.r_[np.outer(d1, x).ravel(), d1, d2 * h, d2], d1, d2


@st.cache_data(show_spinner=False)
def make_data(kind, n, noise, seed):
    rng = np.random.default_rng(seed)
    h = n // 2
    if kind == "Circles":
        r = np.r_[np.full(h, 0.5), np.full(n - h, 1.0)]
        t = rng.uniform(0, 2 * np.pi, n)
        X = np.c_[r * np.cos(t), r * np.sin(t)]
        y = np.r_[np.zeros(h), np.ones(n - h)]
    elif kind == "Moons":
        t1, t2 = rng.uniform(0, np.pi, h), rng.uniform(0, np.pi, n - h)
        X = np.r_[np.c_[np.cos(t1), np.sin(t1)], np.c_[1 - np.cos(t2), 0.5 - np.sin(t2)]]
        y = np.r_[np.zeros(h), np.ones(n - h)]
    else:
        X = rng.uniform(-1, 1, (n, 2))
        y = (X[:, 0] * X[:, 1] > 0).astype(float)
    return X + rng.normal(0, noise, X.shape), y


@st.cache_data(show_spinner=False)
def train_mlp(X, y, hidden, lr, epochs, seed):
    rng = np.random.default_rng(seed)
    W1, b1 = rng.normal(0, 0.8, (2, hidden)), np.zeros(hidden)
    W2, b2 = rng.normal(0, 1, (hidden, 1)) / np.sqrt(hidden), np.zeros(1)
    yc, n, hist, acc = y.reshape(-1, 1), len(y), [], []
    for _ in range(epochs):
        H = np.tanh(X @ W1 + b1)
        P = sigmoid(H @ W2 + b2)
        hist.append(float(-np.mean(yc * np.log(P + 1e-12) + (1 - yc) * np.log(1 - P + 1e-12))))
        acc.append(float(np.mean((P > 0.5) == (yc > 0.5))))
        dZ2 = (P - yc) / n
        dZ1 = (dZ2 @ W2.T) * (1 - H ** 2)
        W2, b2 = W2 - lr * H.T @ dZ2, b2 - lr * dZ2.sum(0)
        W1, b1 = W1 - lr * X.T @ dZ1, b1 - lr * dZ1.sum(0)
    return (W1, b1, W2, b2), hist, acc


def page_backprop():
    st.header("6 · Backpropagation & training a network")
    t1, t2 = st.tabs(["Worked example (2-2-1 network)", "Train a mini network (2-D data)"])
    with t1:
        st.markdown("Network: two inputs → 2 sigmoid hidden units → 1 sigmoid output, loss `L = ½(ŷ − y)²`. "
                    "Backprop = the **chain rule**, applied from the output backwards.")
        with st.expander("Inputs, target & parameters", expanded=True):
            cx = st.columns(3)
            x = np.array([cx[0].number_input("x₁", value=1.0, step=0.1), cx[1].number_input("x₂", value=0.5, step=0.1)])
            y = cx[2].number_input("target y", value=1.0, step=0.1)
            cp = st.columns(9)
            p = np.array([cp[i].number_input(n, value=PD[i], step=0.05, format="%.2f", key=f"bp_{n}")
                          for i, n in enumerate(PN)])
        L, z1, h, z2, yh = fwd(p, x, y)
        g, d1, d2 = backward(p, x, y)
        W1, b1, v, c = p[:4].reshape(2, 2), p[4:6], p[6:8], p[8]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Forward pass")
            for j in range(2):
                st.latex(rf"z^{{(1)}}_{j + 1}={W1[j, 0]:.2f}({x[0]:.2f})+{W1[j, 1]:.2f}({x[1]:.2f})+{b1[j]:.2f}"
                         rf"={z1[j]:.4f}\;\Rightarrow\;h_{j + 1}=\sigma(z)={h[j]:.4f}")
            st.latex(rf"z^{{(2)}}={v[0]:.2f}({h[0]:.4f})+{v[1]:.2f}({h[1]:.4f})+{c:.2f}={z2:.4f}"
                     rf"\;\Rightarrow\;\hat y=\sigma(z^{{(2)}})={yh:.4f}")
            st.latex(rf"L=\tfrac12(\hat y-y)^2=\tfrac12({yh:.4f}-{y:.2f})^2={L:.5f}")
        with c2:
            st.markdown("#### Backward pass (chain rule)")
            st.latex(rf"\delta_2=\frac{{\partial L}}{{\partial z^{{(2)}}}}=(\hat y-y)\,\hat y(1-\hat y)"
                     rf"=({yh - y:.4f})({yh * (1 - yh):.4f})={d2:.5f}")
            for j in range(2):
                st.latex(rf"\delta_{{1,{j + 1}}}=\delta_2\,v_{j + 1}\,h_{j + 1}(1-h_{j + 1})"
                         rf"={d2:.5f}({v[j]:.2f})({h[j] * (1 - h[j]):.4f})={d1[j]:.6f}")
            st.latex(r"\frac{\partial L}{\partial v_j}=\delta_2 h_j,\quad "
                     r"\frac{\partial L}{\partial w_{ji}}=\delta_{1,j}\,x_i,\quad \frac{\partial L}{\partial b}=\delta")
        eps, num = 1e-6, np.zeros(9)
        for i in range(9):
            pp, pm = p.copy(), p.copy()
            pp[i] += eps
            pm[i] -= eps
            num[i] = (fwd(pp, x, y)[0] - fwd(pm, x, y)[0]) / (2 * eps)
        st.markdown("#### Gradient check: backprop vs. numerical differentiation")
        st.dataframe(pd.DataFrame({"parameter": PN, "value": p, "backprop ∂L/∂θ": g.round(6),
                                   "numerical": num.round(6), "|difference|": np.abs(g - num)}),
                     hide_index=True, use_container_width=True)
        st.markdown("#### Train on this one example")
        lr = st.slider("Learning rate", 0.01, 5.0, 1.0, 0.01, key="bp_lr")
        n_steps = st.slider("Steps", 1, 500, 100, key="bp_steps")
        q, ls, ys = p.copy(), [], []
        for _ in range(n_steps):
            ls.append(fwd(q, x, y)[0])
            ys.append(fwd(q, x, y)[4])
            q = q - lr * backward(q, x, y)[0]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        ax[0].plot(ls, color=RED)
        ax[0].set(title="Loss", xlabel="step")
        ax[1].plot(ys, color=BLUE)
        ax[1].axhline(y, ls="--", color="gray")
        ax[1].set(title="Prediction ŷ (dashed = target)", xlabel="step")
        for a_ in ax:
            a_.grid(alpha=0.3)
        fig.tight_layout()
        show(fig)
    with t2:
        st.markdown("A hidden layer lets the network bend its decision boundary. Full-batch gradient descent, "
                    "`tanh` hidden units, sigmoid output and binary cross-entropy loss, all in plain NumPy.")
        c1, c2 = st.columns([1, 2])
        with c1:
            kind = st.selectbox("Dataset", ["Circles", "Moons", "XOR"])
            noise = st.slider("Noise", 0.0, 0.4, 0.1, 0.01)
            hidden = st.slider("Hidden units", 1, 32, 8)
            lr = st.slider("Learning rate", 0.01, 2.0, 0.5, 0.01, key="mlp_lr")
            epochs = st.slider("Epochs", 10, 3000, 800, 10)
            seed = st.number_input("Seed", 0, 999, 1)
        X, yy = make_data(kind, 200, noise, int(seed))
        (W1, b1, W2, b2), hist, acc = train_mlp(X, yy, hidden, lr, epochs, int(seed))
        with c1:
            st.metric("Final loss", f"{hist[-1]:.4f}")
            st.metric("Training accuracy", f"{acc[-1] * 100:.1f} %")
        with c2:
            fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
            g1, g2 = np.meshgrid(np.linspace(-2, 2, 140), np.linspace(-2, 2, 140))
            grid = np.c_[g1.ravel(), g2.ravel()]
            Pg = sigmoid(np.tanh(grid @ W1 + b1) @ W2 + b2).reshape(g1.shape)
            ax[0].contourf(g1, g2, Pg, levels=20, cmap="RdBu_r", alpha=0.7)
            ax[0].scatter(X[:, 0], X[:, 1], c=yy, cmap="coolwarm", edgecolor="k", s=20)
            ax[0].set(title="Decision boundary", aspect="equal", xlim=(-2, 2), ylim=(-2, 2))
            ax[1].plot(hist, color=RED, label="loss")
            ax[1].plot(acc, color=GREEN, label="accuracy")
            ax[1].set(xlabel="epoch", title="Training curves")
            ax[1].legend()
            ax[1].grid(alpha=0.3)
            fig.tight_layout()
            show(fig)
        st.caption("Try: 1 hidden unit on Circles (can't separate) → 8 units (can). Too small a learning rate "
                   "learns slowly; too large becomes unstable.")


# ============================================================ 7 Attention
def positional(n, d):
    pe = np.zeros((n, d))
    for pos in range(n):
        for i in range(0, d, 2):
            ang = pos / 10000 ** (i / d)
            pe[pos, i] = math.sin(ang)
            if i + 1 < d:
                pe[pos, i + 1] = math.cos(ang)
    return pe


def heat(ax, M, xl, yl, title, cmap="Blues"):
    Mf = np.where(np.isinf(M), np.nan, M)
    ax.imshow(Mf, cmap=cmap)
    ax.set_xticks(range(len(xl)))
    ax.set_xticklabels(xl, rotation=45, ha="right")
    ax.set_yticks(range(len(yl)))
    ax.set_yticklabels(yl)
    ax.set_title(title, fontsize=9)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "−∞" if np.isinf(M[i, j]) else f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7)


def page_attention():
    st.header("7 · Self-attention (the heart of Transformers)")
    st.latex(r"\text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V")
    st.markdown("Each token asks a **query**, compares it to every token's **key** (dot product), turns the scores into "
                "weights with softmax, and takes a weighted average of the **values**. Embeddings here are random but "
                "deterministic per word, so the maths (not the meaning) is what you explore.")
    text = st.text_input("Sentence (max 8 words)", "the cat sat on the mat")
    toks = text.split()[:8]
    if len(toks) < 2:
        st.warning("Enter at least two words.")
        return
    c1, c2, c3, c4 = st.columns(4)
    dk = c1.slider("d_k (key/query size)", 2, 16, 4)
    scale = c2.checkbox("Scale by √d_k", True)
    causal = c3.checkbox("Causal mask (GPT-style)", False)
    pos = c4.checkbox("Add positional encoding", True)
    seed = st.slider("Weight seed", 0, 50, 3)
    d = 8
    X = np.array([np.random.default_rng(zlib.crc32(t.lower().encode())).normal(0, 1, d) for t in toks])
    if pos:
        X = X + positional(len(toks), d)
    rng = np.random.default_rng(seed)
    Wq, Wk, Wv = (rng.normal(0, 1 / np.sqrt(d), (d, dk)) for _ in range(3))
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    S = Q @ K.T
    Ss = S / math.sqrt(dk) if scale else S
    if causal:
        Ss = np.where(np.triu(np.ones_like(Ss), 1) > 0, -np.inf, Ss)
    A = softmax(Ss)
    O = A @ V
    st.caption(f"Shapes: X {X.shape} → Q, K, V {Q.shape} · scores {S.shape} · output {O.shape}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    heat(ax[0], Ss, toks, toks, "Scores QKᵀ" + ("/√d_k" if scale else " (unscaled)"), "Oranges")
    heat(ax[1], A, toks, toks, "Attention weights (each row sums to 1)", "Blues")
    ax[0].set_ylabel("query token")
    fig.tight_layout()
    show(fig)
    q = st.selectbox("Walk through one query token", range(len(toks)), format_func=lambda i: f"{i + 1}. {toks[i]}")
    rows = pd.DataFrame({"key token": toks, "raw score q·k": S[q], "scaled": Ss[q], "weight (softmax)": A[q]})
    c1, c2 = st.columns([1.2, 1])
    c1.dataframe(rows.replace(-np.inf, np.nan).round(3), hide_index=True)
    c2.latex(rf"\text{{out}}_{{{q + 1}}}=\sum_j a_j v_j")
    c2.markdown("Output vector: `" + fv(O[q], 3) + "`")
    c2.metric("Largest attention weight", f"{A[q].max():.3f}")
    st.caption("Untick the √d_k scaling and raise d_k: the dot products grow, softmax saturates (one weight → 1) and "
               "gradients vanish. That is why the scaling exists. Repeated words (“the”) are identical without "
               "positional encoding. The causal mask hides future tokens.")


# ============================================================ 8 Probability
def page_prob():
    st.header("8 · Probability: Bayes & maximum likelihood")
    t1, t2 = st.tabs(["Bayes' theorem", "Maximum likelihood (Gaussian)"])
    with t1:
        st.latex(r"P(D\mid +)=\frac{P(+\mid D)\,P(D)}{P(+\mid D)P(D)+P(+\mid\neg D)P(\neg D)}")
        c1, c2 = st.columns([1, 1.2])
        with c1:
            prior = st.slider("Prior P(D) (prevalence) %", 0.1, 50.0, 1.0, 0.1) / 100
            sens = st.slider("Sensitivity P(+|D) %", 50.0, 100.0, 99.0, 0.5) / 100
            spec = st.slider("Specificity P(−|¬D) %", 50.0, 100.0, 99.0, 0.5) / 100
            pp = sens * prior + (1 - spec) * (1 - prior)
            post = sens * prior / pp
            st.latex(rf"P(+)=({sens:.3f})({prior:.3f})+({1 - spec:.3f})({1 - prior:.3f})={pp:.4f}")
            st.latex(rf"P(D\mid +)=\frac{{{sens * prior:.4f}}}{{{pp:.4f}}}={post * 100:.1f}\%")
            st.metric("Probability of actually having D after a positive test", f"{post * 100:.1f} %")
        with c2:
            N = 10000
            tp, fn = N * prior * sens, N * prior * (1 - sens)
            fp, tn = N * (1 - prior) * (1 - spec), N * (1 - prior) * spec
            st.markdown(f"**Natural frequencies: out of {N:,} people**")
            st.dataframe(pd.DataFrame({"": ["Has D", "No D"], "Test +": [round(tp, 1), round(fp, 1)],
                                       "Test −": [round(fn, 1), round(tn, 1)]}), hide_index=True)
            fig, ax = plt.subplots(figsize=(5, 2.8))
            ax.barh(["Positive tests"], [tp], color=GREEN, label="true positives")
            ax.barh(["Positive tests"], [fp], left=[tp], color=RED, label="false positives")
            ax.legend()
            ax.set_xlabel("people")
            fig.tight_layout()
            show(fig)
        st.caption("Even a 99 %-accurate test gives only ~50 % when the condition is rare (1 %). The same logic "
                   "applies to spam filters and fraud detectors: **always consider the base rate**.")
    with t2:
        st.markdown("Training a model usually means **maximising the likelihood** of the data. For Gaussian data this "
                    "equals minimising squared error; for classification it equals minimising cross-entropy.")
        c1, c2 = st.columns([1, 1.5])
        with c1:
            mu_t = st.slider("True mean μ", -5.0, 5.0, 1.0, 0.1)
            sd_t = st.slider("True std σ", 0.3, 3.0, 1.0, 0.1)
            n = st.slider("Sample size n", 2, 500, 30)
            seed = st.number_input("Seed", 0, 999, 7, key="mle_seed")
            data = np.random.default_rng(int(seed)).normal(mu_t, sd_t, n)
            mu_h, sd_h = data.mean(), data.std()
            st.latex(rf"\hat\mu=\frac{{1}}{{n}}\sum x_i={mu_h:.3f},\qquad \hat\sigma=\sqrt{{\tfrac1n\sum(x_i-\hat\mu)^2}}={sd_h:.3f}")
            st.latex(r"\ln L(\mu)=-\tfrac n2\ln(2\pi\sigma^2)-\sum_i\frac{(x_i-\mu)^2}{2\sigma^2}")
        with c2:
            mus = np.linspace(mu_t - 4, mu_t + 4, 300)
            ll = np.array([np.sum(-0.5 * np.log(2 * np.pi * sd_h ** 2) - (data - m) ** 2 / (2 * sd_h ** 2)) for m in mus])
            fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
            ax[0].hist(data, bins=20, density=True, color="#aed6f1", edgecolor="w")
            xs = np.linspace(mu_t - 5 * sd_t, mu_t + 5 * sd_t, 200)
            ax[0].plot(xs, np.exp(-(xs - mu_h) ** 2 / (2 * sd_h ** 2)) / (sd_h * math.sqrt(2 * math.pi)), color=RED,
                       label="fitted")
            ax[0].plot(xs, np.exp(-(xs - mu_t) ** 2 / (2 * sd_t ** 2)) / (sd_t * math.sqrt(2 * math.pi)), "--",
                       color="k", label="true")
            ax[0].legend()
            ax[0].set(title="Data & fitted Gaussian")
            ax[1].plot(mus, ll, color=BLUE)
            ax[1].axvline(mu_h, color=RED, ls="--")
            ax[1].set(xlabel="candidate μ", ylabel="log-likelihood", title="Peak at the sample mean")
            ax[1].grid(alpha=0.3)
            fig.tight_layout()
            show(fig)


# ============================================================ 9 PCA
def page_pca():
    st.header("9 · PCA: eigenvectors of the covariance matrix")
    st.markdown("PCA finds the directions of greatest variance. It's the idea behind compressing embeddings and "
                "behind the SVD used in many ML methods.")
    c1, c2 = st.columns([1, 1.5])
    with c1:
        ang = st.slider("Rotation of cloud [°]", 0, 180, 35)
        s1 = st.slider("Spread along main axis", 0.2, 4.0, 2.5, 0.1)
        s2 = st.slider("Spread along minor axis", 0.1, 4.0, 0.7, 0.1)
        n = st.slider("Points", 20, 500, 150)
        seed = st.number_input("Seed", 0, 999, 4, key="pca_seed")
    rng = np.random.default_rng(int(seed))
    th = math.radians(ang)
    Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    X = (rng.normal(size=(n, 2)) * [s1, s2]) @ Rm.T + np.array([2.0, 1.0])
    mu = X.mean(0)
    Xc = X - mu
    C = Xc.T @ Xc / (n - 1)
    vals, vecs = np.linalg.eigh(C)
    o = np.argsort(vals)[::-1]
    vals, vecs = vals[o], vecs[:, o]
    ev = vals / vals.sum()
    proj = (Xc @ vecs[:, :1]) @ vecs[:, :1].T + mu
    err = float(np.mean(np.sum((X - proj) ** 2, axis=1)))
    with c1:
        st.latex(rf"C=\frac{{1}}{{n-1}}X_c^{{\top}}X_c=\begin{{bmatrix}}{C[0, 0]:.2f}&{C[0, 1]:.2f}\\{C[1, 0]:.2f}&{C[1, 1]:.2f}\end{{bmatrix}}")
        st.latex(rf"\lambda_1={vals[0]:.3f},\;\lambda_2={vals[1]:.3f}")
        st.latex(rf"\mathbf u_1={fv(vecs[:, 0], 3)}\;\text{{(PC1)}}")
        st.metric("Variance explained by PC1", f"{ev[0] * 100:.1f} %")
        st.metric("Reconstruction error using 1 component", f"{err:.3f}")
    with c2:
        fig, ax = plt.subplots(figsize=(6.4, 5.4))
        ax.scatter(X[:, 0], X[:, 1], s=14, alpha=0.5, color=BLUE)
        for i in range(min(n, 40)):
            ax.plot([X[i, 0], proj[i, 0]], [X[i, 1], proj[i, 1]], color="gray", lw=0.5)
        ax.scatter(proj[:, 0], proj[:, 1], s=8, color=ORANGE)
        for k, col in ((0, RED), (1, GREEN)):
            v = vecs[:, k] * 2 * math.sqrt(vals[k])
            ax.annotate("", xy=mu + v, xytext=mu, arrowprops=dict(arrowstyle="->", color=col, lw=3))
            ax.text(*(mu + v * 1.1), f"PC{k + 1}", color=col, fontsize=12, fontweight="bold")
        ax.set(aspect="equal", title="Data, principal axes and 1-D projection (orange)")
        ax.grid(alpha=0.3)
        show(fig)
    st.caption("Eigenvalues = variance along each principal axis. Keeping only PC1 projects every point onto the red "
               "line; the information lost is the variance along PC2.")


# ============================================================ Quiz
QUIZ = [
    ("Dot product of (2, 3) and (4, −1)?", ["5", "11", "8", "6"], 0, "2×4 + 3×(−1) = 8 − 3 = 5."),
    ("Cosine similarity of two vectors pointing in exactly the same direction?", ["0", "1", "−1", "Depends on length"], 1,
     "cos 0° = 1, and cosine similarity ignores vector length."),
    ("What does a gradient-descent step do?", ["Moves along the gradient", "Moves against the gradient",
                                               "Sets the gradient to zero", "Doubles the loss"], 1,
     "θ ← θ − η∇f moves downhill."),
    ("If the learning rate is far too large, training will most likely…", ["Converge faster", "Overshoot and diverge",
                                                                          "Always find the global minimum", "Stop immediately"], 1,
     "Steps overshoot the minimum; the loss can grow without bound."),
    ("Softmax of logits [0, 0, 0, 0] gives each class probability…", ["0", "0.25", "0.5", "1"], 1,
     "Equal logits → equal probabilities: 1/4 each."),
    ("Cross-entropy loss if the model assigns p = 0.5 to the true class?", ["0.5", "0.693", "1", "0"], 1,
     "−ln(0.5) = ln 2 ≈ 0.693."),
    ("Why does attention divide scores by √d_k?", ["To make it faster", "To keep dot products from growing with "
                                                    "dimension and saturating softmax", "To normalise the values V",
                                                    "To add positional information"], 1,
     "Dot products of d_k-dimensional vectors have variance ∝ d_k; scaling keeps softmax gradients healthy."),
    ("det of [[2, 0], [0, 3]] and its meaning?", ["5: sum of entries", "6: areas are scaled by 6", "0: it flattens space",
                                                  "1: no change"], 1, "ad − bc = 6, so areas are multiplied by 6."),
    ("Which rule does backpropagation rely on?", ["Chain rule", "Bayes' rule", "Pythagoras", "L'Hôpital's rule"], 0,
     "Gradients flow backwards by multiplying local derivatives: the chain rule."),
    ("A test is 99 % sensitive and 99 % specific; prevalence is 1 %. P(disease | positive)?", ["99 %", "50 %", "1 %",
                                                                                              "90 %"], 1,
     "True positives = 0.99 × 0.01 and false positives = 0.01 × 0.99: equal, so 50 %.")]


def page_quiz():
    st.header("📝 Quiz")
    with st.form("quiz"):
        ans = [st.radio(f"**Q{i + 1}. {q}**", opts, index=None, key=f"q{i}") for i, (q, opts, _, _) in enumerate(QUIZ)]
        done = st.form_submit_button("Check answers")
    if done:
        score = 0
        for i, ((q, opts, ok, why), a) in enumerate(zip(QUIZ, ans)):
            if a == opts[ok]:
                score += 1
                st.success(f"Q{i + 1} ✓ {why}")
            else:
                st.error(f"Q{i + 1} ✗ Correct: **{opts[ok]}**. {why}")
        st.metric("Score", f"{score} / {len(QUIZ)}")


# ============================================================ Navigation
PAGES = {"🏠 Home": page_home, "1 · Vectors": page_vectors, "2 · Matrices": page_matrices,
         "3 · Gradient descent": page_gradient, "4 · Neuron": page_neuron, "5 · Softmax & loss": page_softmax,
         "6 · Backprop & training": page_backprop, "7 · Attention": page_attention,
         "8 · Probability": page_prob, "9 · PCA": page_pca, "📝 Quiz": page_quiz}
st.sidebar.title("🧮 AI Maths Lab")
choice = st.sidebar.radio("Module", list(PAGES))
st.sidebar.caption("Educational demos: small models and toy data to build intuition.")
PAGES[choice]()
