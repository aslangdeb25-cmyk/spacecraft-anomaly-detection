# Spacecraft Telemetry Anomaly Detection (NASA SMAP & MSL)

**Live Demo:** [Launch the Interactive Streamlit App](https://spacecraft-anomaly-detection-lwc2faqhn9aack6jlezyw6.streamlit.app)

An end-to-end multivariate time-series anomaly detector built on real telemetry from NASA's **SMAP** satellite and **Curiosity (MSL)** rover, featuring baseline comparisons, alert-rate auditing, dynamic thresholding, and an interactive Streamlit dashboard.

## Why This Matters
Real-world failures in spacecraft, industrial machinery, and robotics are rare and unpredictable. Instead of training on failure classes, this pipeline trains a **2-layer PyTorch LSTM** strictly on normal sensor history (plus spacecraft command channels) to forecast the next telemetry value, then flags statistically unusual prediction errors—both sudden spikes and unnatural flatlines.

## Approach
1. **Data:** 8 channels across NASA JPL's `telemanom` dataset (4 SMAP with 25 features, 4 MSL with 55 features) loaded via Kaggle (`patrickfleith/nasa-anomaly-detection-dataset-smap-msl`).
2. **Model:** 2-layer LSTM (`hidden_dim=80`, `dropout=0.3`, sliding window `seq_len=50`) trained on normal telemetry for 15 epochs per channel (`12.6s` total on a Colab T4 GPU).
3. **Post-processing & Audit:** EWMA error smoothing (`span=50`), warm-up trimming, event gap merging, minimum-duration filtering, and an explicit **Alert%** audit to catch alarm spam masked by generous Event F1 overlap scoring.
4. **Thresholding Upgrade:** Two-sided, median-centered **dynamic thresholding** inspired by NASA JPL's `telemanom` objective to handle both downward error drops (like `P-1`) and tiny-variance scale explosions (like `A-1`, `C-2`, and `D-14`).

## 8-Channel Benchmark Results
| Method | Events Caught | Total False Alarms | Avg Event F1 | Avg Pointwise F1 | Avg Alert Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Simple Baseline (Static 3σ) | 5/13 | 1 | 0.375 | 0.080 | 28.1% |
| 2-Layer LSTM (Static 3σ) | 10/13 | 39 | 0.712 | 0.302 | 21.6% |
| **2-Layer LSTM (Dynamic Threshold)** | **7/13** | **1** | **0.688** | **0.252** | **1.3%** |

### Per-Channel Dynamic Threshold Results
| Channel | Spacecraft | True | Dyn `z` | Caught | FP | Alert % | Event F1 | Pointwise F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P-1` | SMAP | 3 | 6.50 | 1/3 | 0 | 0.3% | 0.500 | 0.074 |
| `A-1` | SMAP | 1 | 10.25 | 1/1 | 0 | 0.3% | 1.000 | 0.455 |
| `A-2` | SMAP | 1 | 4.75 | 0/1 | 1 | 0.2% | 0.000 | 0.000 |
| `A-3` | SMAP | 1 | 8.25 | 1/1 | 0 | 0.2% | 1.000 | 0.149 |
| `C-1` | MSL | 2 | 5.50 | 1/2 | 0 | 0.7% | 0.667 | 0.092 |
| `C-2` | MSL | 2 | 2.75 | 1/2 | 0 | 1.6% | 0.667 | 0.359 |
| `D-14` | MSL | 2 | 2.50 | 1/2 | 0 | 6.4% | 0.667 | 0.835 |
| `D-15` | MSL | 1 | 2.75 | 1/1 | 0 | 0.9% | 1.000 | 0.055 |

![Benchmark Comparison](benchmark_comparison.png)

## Key Insights & Limitations
- **Alert-rate auditing caught fake wins:** Under a static `±3σ` baseline, `A-1` (`100.0%` flagged) and `C-2` (`95.7%` flagged) scored `1.0` Event F1 despite weak Pointwise F1 (`0.020` and `0.138`).
- **False-alarm collapse:** Dynamic thresholding cut total LSTM false alarms from **39 to 1** (~97% reduction) and alert rate from **21.6% to 1.3%**, lifting `A-1` to `1.000` Event F1 (`0.455` PWF1, `0` FP) and `D-14` to `0.835` Pointwise F1 (`0` FP).
- **Recall tradeoff & next steps:** `A-2` missed its single anomaly under dynamic thresholding and accounted for the lone false alarm. Scaling to all 82 channels and comparing against an Autoencoder or Isolation Forest are natural next steps.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
