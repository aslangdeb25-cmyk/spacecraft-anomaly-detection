import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import f1_score

st.set_page_config(page_title="Spacecraft Anomaly Detector", layout="wide")


@st.cache_data
def load_artifacts():
    with open("telemetry_artifacts.pkl", "rb") as f:
        artifacts = pickle.load(f)
    bench = pd.read_csv("benchmark_results.csv")
    return artifacts, bench


def get_intervals(arr):
    if len(arr) == 0:
        return []
    padded = np.concatenate([[0], arr, [0]])
    diffs = np.diff(padded)
    return list(zip(np.where(diffs == 1)[0], np.where(diffs == -1)[0] - 1))


def clean_events(mask, min_len=15, merge_gap=20):
    intervals = get_intervals(mask)
    if not intervals:
        return np.zeros_like(mask), []
    merged = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s - merged[-1][1] <= merge_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    kept = [(s, e) for s, e in merged if (e - s + 1) >= min_len]
    cleaned = np.zeros_like(mask)
    for s, e in kept:
        cleaned[s : e + 1] = 1
    return cleaned, kept


def score_mask(y_true, y_pred, true_ints):
    pw_f1 = f1_score(y_true, y_pred, zero_division=0)
    pred_ints = get_intervals(y_pred)
    detected = set()
    fp_ev = 0
    for ps, pe in pred_ints:
        hits = [i for i, (ts, te) in enumerate(true_ints) if ps <= te and pe >= ts]
        if hits:
            detected.update(hits)
        else:
            fp_ev += 1
    tp_ev = len(detected)
    fn_ev = len(true_ints) - tp_ev
    ev_p = tp_ev / (tp_ev + fp_ev) if (tp_ev + fp_ev) > 0 else 0.0
    ev_r = tp_ev / (tp_ev + fn_ev) if (tp_ev + fn_ev) > 0 else 0.0
    ev_f1 = 2 * ev_p * ev_r / (ev_p + ev_r) if (ev_p + ev_r) > 0 else 0.0
    return pw_f1, ev_f1, tp_ev, len(true_ints), fp_ev, pred_ints


def dynamic_threshold_detect(score_arr, min_len=15, merge_gap=20,
                             z_range=np.arange(2.0, 10.5, 0.25), max_alert_frac=0.25):
    dev = np.abs(score_arr - np.median(score_arr))
    mu, sd = float(np.mean(dev)), float(np.std(dev))
    if sd < 1e-8:
        return np.zeros(len(dev), dtype=int), [], np.inf, np.nan, dev

    best_obj, best_eps, best_z = -np.inf, mu + 10.5 * sd, np.nan
    for z in z_range:
        eps = mu + z * sd
        above = dev > eps
        n_above = int(np.sum(above))
        if n_above < min_len or n_above > max_alert_frac * len(dev):
            continue
        below = dev[~above]
        if len(below) < 2:
            continue
        d_mu = (mu - np.mean(below)) / (mu + 1e-8)
        d_sd = (sd - np.std(below)) / (sd + 1e-8)
        n_seq = len(get_intervals(above.astype(int)))
        obj = (d_mu + d_sd) / (n_above + n_seq ** 2)
        if obj > best_obj:
            best_obj, best_eps, best_z = obj, eps, float(z)

    raw_mask = (dev > best_eps).astype(int)
    cleaned, kept = clean_events(raw_mask, min_len=min_len, merge_gap=merge_gap)
    return cleaned, kept, best_eps, best_z, dev


artifacts, bench_df = load_artifacts()
channels = list(artifacts.keys())

st.title("NASA Spacecraft Telemetry Anomaly Detector")
st.caption(
    "2-Layer LSTM forecasting model trained on normal SMAP satellite and Curiosity (MSL) "
    "rover telemetry, audited with adaptive dynamic thresholding."
)

tab_explorer, tab_benchmark = st.tabs(["Interactive Explorer", "8-Channel Benchmark"])

with tab_explorer:
    with st.sidebar:
        st.header("Controls")
        channel = st.selectbox("Telemetry Channel", channels, index=0)
        detector = st.radio(
            "Detection Method",
            [
                "LSTM (Dynamic Threshold)",
                "LSTM (Static 3σ)",
                "Simple Baseline (Static 3σ)",
            ],
        )
        min_len = st.slider("Min Event Length (steps)", 5, 100, 15, step=5)
        merge_gap = st.slider("Merge Gap (steps)", 0, 60, 20, step=5)
        z_thresh = None
        if detector != "LSTM (Dynamic Threshold)":
            z_thresh = st.slider("Z-Score Threshold (±σ)", 1.5, 8.0, 3.0, step=0.5)

    art = artifacts[channel]
    tel = art["telemetry"]
    off = art["offset"]
    t_axis = np.arange(len(tel)) + off

    eval_true = np.zeros(len(tel), dtype=int)
    for s, e in art["true_ranges"]:
        eval_true[s : e + 1] = 1
    true_ints = get_intervals(eval_true)

    if detector == "LSTM (Dynamic Threshold)":
        score_series = art["z_lstm"]
        mask, _, eps, chosen_z, plot_signal = dynamic_threshold_detect(
            score_series, min_len=min_len, merge_gap=merge_gap
        )
        y_label = "|Z − Median(Z)|"
        thresh_label = (
            f"Dynamic cutoff ({eps:.2f}, z={chosen_z:.2f})"
            if not np.isnan(chosen_z)
            else "No cutoff triggered"
        )
    else:
        plot_signal = art["z_lstm"] if "LSTM" in detector else art["z_base"]
        mask, _ = clean_events(
            (np.abs(plot_signal) > z_thresh).astype(int),
            min_len=min_len,
            merge_gap=merge_gap,
        )
        y_label = "Z-Score (σ)"
        thresh_label = f"±{z_thresh:.1f}σ"

    pw_f1, ev_f1, tp_ev, n_tr, fp_ev, pred_ints = score_mask(eval_true, mask, true_ints)
    alert_pct = 100.0 * float(np.mean(mask))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Spacecraft", art["spacecraft"])
    c2.metric("Events Caught", f"{tp_ev}/{n_tr}")
    c3.metric("False Alarms", f"{fp_ev}")
    c4.metric("Event F1", f"{ev_f1:.3f}")
    c5.metric("Alert Rate", f"{alert_pct:.1f}%")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 6.2), sharex=True)

    ax1.plot(t_axis, tel, color="#1f77b4", lw=0.9, label="Telemetry")
    for i, (s, e) in enumerate(art["true_ranges"]):
        ax1.axvspan(s + off, e + off, color="red", alpha=0.25, label="True Anomaly" if i == 0 else "")
    for i, (s, e) in enumerate(pred_ints):
        ax1.axvspan(s + off, e + off, color="orange", alpha=0.38, label="Detected Event" if i == 0 else "")
    ax1.set_title(
        f"Channel {channel} ({art['spacecraft']}) — {detector} | "
        f"Event F1: {ev_f1:.3f} | Pointwise F1: {pw_f1:.3f}"
    )
    ax1.set_ylabel("Scaled Sensor Value")
    ax1.legend(loc="upper right", ncol=3)
    ax1.grid(alpha=0.3)

    ax2.plot(t_axis, plot_signal, color="purple", lw=1.0, label=y_label)
    if detector == "LSTM (Dynamic Threshold)":
        if np.isfinite(eps):
            ax2.axhline(eps, color="black", ls="--", lw=1.0, label=thresh_label)
    else:
        ax2.axhline(z_thresh, color="black", ls="--", lw=1.0, label=thresh_label)
        ax2.axhline(-z_thresh, color="black", ls="--", lw=1.0)
    for s, e in art["true_ranges"]:
        ax2.axvspan(s + off, e + off, color="red", alpha=0.2)
    for s, e in pred_ints:
        ax2.axvspan(s + off, e + off, color="orange", alpha=0.3)
    ax2.set_xlabel("Timestep")
    ax2.set_ylabel(y_label)
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab_benchmark:
    st.subheader("Locked 8-Channel Benchmark (4 SMAP + 4 MSL)")
    st.image("benchmark_comparison.png", caption="Baseline vs. Static 3σ LSTM vs. Dynamic-Threshold LSTM")
    st.dataframe(bench_df)
    st.markdown(
        """
        **Key Findings**
        - **Baseline alarm spam:** Static 3σ raw-telemetry thresholding averaged a `28.1%` alert rate (`100.0%` on `A-1`, `95.7%` on `C-2`), creating inflated `1.0` Event F1 scores alongside low Pointwise F1 (`0.080` avg).
        - **Dynamic thresholding payoff:** Centering on each channel's test median and choosing the threshold dynamically cut the LSTM average alert rate from `21.6%` to `1.3%` and total false alarms from `39` to `1`, while keeping Event F1 at `0.688` (vs. `0.375` baseline) and lifting Pointwise F1 to `0.252` (vs. `0.080` baseline).
        - **Known failure mode:** On `A-2` (SMAP), dynamic thresholding missed the single anomaly (`0/1`) and produced the suite's only false alarm (`1` total across all 8 channels vs. `39` with static `3σ`). Meanwhile, `C-2` (MSL) improved from `0.142` to `0.359` Pointwise F1 with `0` false alarms at `1.6%` alert rate.
        """
    )
