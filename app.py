"""
app.py — Live BTC Price Range Forecasting Dashboard
====================================================

Self-contained Streamlit dashboard. All model functions (FIGARCH fit,
Cyber-GBM simulation, rolling entropy) are included inline so this file
runs standalone without any extra modules.

Usage:
    streamlit run app.py
"""

import json
import os
import time
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import scipy.stats as stats
import streamlit as st
from arch import arch_model


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="BTC Range Forecast",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px; padding: 16px 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }
    div[data-testid="stMetric"] label {
        color: #8892b0 !important; font-size: 0.85rem !important;
        font-weight: 500 !important; letter-spacing: 0.5px; text-transform: uppercase;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #e6f1ff !important; font-weight: 600 !important;
    }

    .main-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 24px 32px; border-radius: 16px; margin-bottom: 24px;
        border: 1px solid rgba(255, 255, 255, 0.06);
    }
    .main-header h1 { color: #e6f1ff; font-size: 2rem; font-weight: 700; margin: 0; }
    .main-header p { color: #8892b0; font-size: 0.95rem; margin: 4px 0 0 0; }

    .price-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #0f3460 100%);
        border-radius: 16px; padding: 28px; text-align: center;
        border: 1px solid rgba(100, 255, 218, 0.15);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
    }
    .price-card .label { color: #64ffda; font-size: 0.85rem; font-weight: 600;
        text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 8px; }
    .price-card .price { color: #e6f1ff; font-size: 2.8rem; font-weight: 700; }
    .price-card .subtitle { color: #8892b0; font-size: 0.8rem; margin-top: 4px; }

    .range-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #1e3a5f 100%);
        border-radius: 16px; padding: 28px; text-align: center;
        border: 1px solid rgba(255, 107, 107, 0.15);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
    }
    .range-card .label { color: #ff6b6b; font-size: 0.85rem; font-weight: 600;
        text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 8px; }
    .range-card .range { color: #e6f1ff; font-size: 1.6rem; font-weight: 600; }
    .range-card .range .separator { color: #8892b0; font-size: 1.2rem; margin: 0 8px; }
    .range-card .subtitle { color: #8892b0; font-size: 0.8rem; margin-top: 4px; }

    hr { border-color: rgba(255, 255, 255, 0.06) !important; margin: 20px 0 !important; }
    .stDataFrame { border-radius: 12px; overflow: hidden; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Model functions (copied from starter — self-contained)
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600)
def fetch_btc_hourly(limit=500):
    """Fetch BTCUSDT 1h candles from Binance. Cached for 1 hour."""
    url = "https://data-api.binance.vision/api/v3/klines"
    params = {"symbol": "BTCUSDT", "interval": "1h", "limit": limit}
    r = requests.get(url, params=params, timeout=10)
    r.raise_for_status()
    data = r.json()
    closes = pd.Series(
        [float(k[4]) for k in data],
        index=pd.to_datetime([k[0] for k in data], unit='ms')
    )
    return closes


def rolling_entropy(x, window=60, bins=20):
    """Shannon entropy in a sliding window. High = uncertain regime."""
    def ent(v):
        p, _ = np.histogram(v, bins=bins, density=True)
        p = p[p > 0]
        return -np.sum(p * np.log(p))
    return x.rolling(window).apply(ent, raw=True)


def predict_range_figarch(prices_series, n_sims=10_000):
    """Fit FIGARCH + Cyber-GBM on prices_series, return (lower, upper) 95% CI.

    This runs the full pipeline: FIGARCH fit → entropy/momentum → Cyber-GBM MC.

    Args:
        prices_series: pd.Series of close prices (oldest to newest).
        n_sims: Monte Carlo paths.

    Returns:
        (lower_bound, upper_bound) as floats.
    """
    log_ret = np.log(prices_series / prices_series.shift(1)).dropna()
    mu = log_ret.mean()
    S0 = prices_series.iloc[-1]

    # FIGARCH fit
    am = arch_model(log_ret * 100, vol='FIGARCH', p=1, o=0, q=1, dist='studentst')
    res = am.fit(disp='off')
    sigma_fig = res.conditional_volatility / 100
    resid = (log_ret * 100 - res.params['mu']) / res.conditional_volatility
    nu = max(4, stats.t.fit(resid, floc=0, fscale=1)[0])

    # Derived series
    H_series = rolling_entropy(resid)
    M_series = log_ret.abs().rolling(60).mean()
    bar_sigma2 = (sigma_fig**2).mean()
    redundancy = 1 + 0.1 * np.log1p(
        prices_series.rolling(5).var() / prices_series.rolling(20).var())
    info_filter = (H_series > H_series.mean()).astype(float)

    # Base params
    H_max, M_max = H_series.max(), M_series.max()
    a0, d0 = 0.5, 0.3
    if a0 * H_max + d0 * M_max >= 1:
        f = 0.95 / (a0 * H_max + d0 * M_max)
        a0 *= f
        d0 *= f
    bp = {'alpha': a0, 'delta': d0, 'gamma': 0.2, 'kappa': 0.1, 'eta': 1e-3}

    # Clean NaNs from rolling windows
    H_clean = H_series.dropna()
    M_clean = M_series.dropna()
    red_clean = redundancy.dropna()
    if_clean = info_filter.dropna()

    # Monte Carlo
    dt = 1
    results = np.zeros(n_sims)
    for sim in range(n_sims):
        sigma2 = sigma_fig.iloc[-1] ** 2
        Hm = H_clean.max() if H_clean.max() > 0 else 1.0
        Mm = M_clean.max() if M_clean.max() > 0 else 1.0
        p = bp.copy()

        H_val = min(H_clean.iloc[-1] / Hm, 1.0)
        M_val = min(M_clean.iloc[-1] / Mm, 1.0)
        crisis = (H_val > 0.8) or (M_val > 0.8)
        delta_t = p['delta'] if crisis else 0.0
        sigma2 = (
            sigma_fig.iloc[-1]**2 * (1 + p['alpha'] * H_val + delta_t * M_val)
            + p['gamma'] * (bar_sigma2 - sigma2)
        )
        sigma2 *= max(1e-12, red_clean.iloc[-1])
        sigma2 *= 1 + 0.5 * if_clean.iloc[-1]
        sigma2 = max(1e-6, min(sigma2, 0.5))

        Z = np.random.standard_t(nu) * np.sqrt((nu - 2) / nu)
        S1 = S0 * np.exp((mu - 0.5 * sigma2) * dt + np.sqrt(sigma2 * dt) * Z)
        results[sim] = S1

    lower = float(np.percentile(results, 2.5))
    upper = float(np.percentile(results, 97.5))
    return lower, upper


# ---------------------------------------------------------------------------
# Backtest metrics — hardcoded from Part A, overridden if JSONL exists
# ---------------------------------------------------------------------------

BACKTEST_METRICS = {
    "coverage_95": 0.9864,
    "mean_width": 1486.60,
    "mean_winkler_95": 1654.84,
}

BACKTEST_FILE = "backtest_results.jsonl"
if os.path.exists(BACKTEST_FILE):
    try:
        with open(BACKTEST_FILE, "r") as f:
            _preds = [json.loads(line) for line in f if line.strip()]
        if _preds:
            alpha = 0.05
            covs, ws, wks = [], [], []
            for p in _preds:
                L, U, a = p['lower'], p['upper'], p['actual']
                w = U - L
                covs.append(int(L <= a <= U))
                ws.append(w)
                s = w
                if a < L:
                    s += (2/alpha) * (L - a)
                elif a > U:
                    s += (2/alpha) * (a - U)
                wks.append(s)
            BACKTEST_METRICS = {
                "coverage_95": np.mean(covs),
                "mean_width": np.mean(ws),
                "mean_winkler_95": np.mean(wks),
            }
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Prediction log persistence (local JSONL)
# ---------------------------------------------------------------------------

PREDICTIONS_LOG_FILE = "predictions_log.jsonl"


def load_prediction_log():
    """Load prediction log from disk."""
    if not os.path.exists(PREDICTIONS_LOG_FILE):
        return []
    entries = []
    with open(PREDICTIONS_LOG_FILE, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return entries


def save_prediction_log(entries):
    """Overwrite the prediction log."""
    with open(PREDICTIONS_LOG_FILE, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")


def fill_actuals(entries):
    """Fill in actual prices for past predictions whose target hour has passed."""
    now_ms = int(time.time() * 1000)
    needs_fill = [e for e in entries if e.get("actual") is None]
    if not needs_fill:
        return entries

    oldest_target_ms = min(e["target_timestamp"] for e in needs_fill)
    if oldest_target_ms > now_ms:
        return entries

    hours_back = min(max(1, int((now_ms - oldest_target_ms) / 3_600_000) + 2), 500)
    try:
        prices_fill = fetch_btc_hourly(limit=hours_back)
        ts_to_price = {int(t.timestamp() * 1000): float(v)
                       for t, v in prices_fill.items()}
        for entry in entries:
            if entry.get("actual") is None:
                target_ts = entry["target_timestamp"]
                if target_ts <= now_ms and target_ts in ts_to_price:
                    entry["actual"] = ts_to_price[target_ts]
                    entry["hit"] = (entry["lower"] <= entry["actual"] <= entry["upper"])
    except Exception as e:
        st.warning(f"Could not fetch actuals: {e}")
    return entries


def append_prediction(lower, upper, current_ts_ms):
    """Append a new prediction, deduplicating by target hour."""
    target_ts_ms = current_ts_ms + 3_600_000
    entries = load_prediction_log()

    existing_targets = {e["target_timestamp"] for e in entries}
    if target_ts_ms in existing_targets:
        return entries

    new_entry = {
        "prediction_made_at": datetime.now(timezone.utc).isoformat(),
        "based_on_bar": current_ts_ms,
        "target_timestamp": target_ts_ms,
        "target_time_utc": datetime.fromtimestamp(
            target_ts_ms / 1000, tz=timezone.utc
        ).strftime("%Y-%m-%d %H:%M"),
        "lower": round(lower, 2),
        "upper": round(upper, 2),
        "actual": None,
        "hit": None,
    }
    entries.append(new_entry)
    entries = fill_actuals(entries)
    save_prediction_log(entries)
    return entries


# ---------------------------------------------------------------------------
# Main dashboard
# ---------------------------------------------------------------------------

def main():
    st.markdown("""
    <div class="main-header">
        <h1>₿ BTC Price Range Forecast</h1>
        <p>FIGARCH + Cyber-GBM Monte Carlo · Student-t shocks · 95% prediction interval · 1h horizon</p>
    </div>
    """, unsafe_allow_html=True)

    # --- Backtest metrics ---
    st.markdown("##### 📊 30-Day Backtest Performance")
    m1, m2, m3 = st.columns(3)
    m1.metric("Coverage (95% CI)", f"{BACKTEST_METRICS['coverage_95']:.1%}",
              help="Fraction of bars where actual ∈ [lower, upper]. Target ≈ 95%.")
    m2.metric("Mean Interval Width", f"${BACKTEST_METRICS['mean_width']:,.0f}",
              help="Average interval width. Narrower is better.")
    m3.metric("Mean Winkler Score", f"${BACKTEST_METRICS['mean_winkler_95']:,.0f}",
              help="Winkler score — penalizes width + misses. Lower is better.")
    st.divider()

    # --- Fetch & predict ---
    with st.spinner("Fetching latest BTCUSDT data & fitting FIGARCH..."):
        try:
            prices_live = fetch_btc_hourly(limit=500)
        except Exception as e:
            st.error(f"Failed to fetch data: {e}")
            st.stop()

    current_price = float(prices_live.iloc[-1])
    current_ts = int(prices_live.index[-1].timestamp() * 1000)
    last_bar_time = prices_live.index[-1]

    lower, upper = predict_range_figarch(prices_live, n_sims=10_000)

    # --- Log prediction ---
    prediction_log = append_prediction(lower, upper, current_ts)

    # --- Display ---
    col_price, col_range = st.columns(2)
    with col_price:
        st.markdown(f"""
        <div class="price-card">
            <div class="label">Current BTC Price</div>
            <div class="price">${current_price:,.2f}</div>
            <div class="subtitle">Last close · {last_bar_time.strftime('%Y-%m-%d %H:%M')} UTC</div>
        </div>
        """, unsafe_allow_html=True)

    target_time = last_bar_time + timedelta(hours=1)
    interval_width = upper - lower
    with col_range:
        st.markdown(f"""
        <div class="range-card">
            <div class="label">Predicted Range (Next Hour)</div>
            <div class="range">${lower:,.2f}<span class="separator">—</span>${upper:,.2f}</div>
            <div class="subtitle">95% CI · Width: ${interval_width:,.2f} · Target: {target_time.strftime('%H:%M')} UTC</div>
        </div>
        """, unsafe_allow_html=True)
    st.divider()

    # --- Chart ---
    st.markdown("##### 📈 Price Chart with Prediction Range")
    chart_n = 50
    chart_prices = prices_live.iloc[-chart_n:]
    chart_dates = chart_prices.index.tolist()
    chart_closes = chart_prices.values.tolist()
    future_time = last_bar_time + timedelta(hours=1)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=chart_dates, y=chart_closes, mode='lines+markers',
        name='BTC Close', line=dict(color='#FF9800', width=2.5),
        marker=dict(size=4, color='#FF9800'),
        hovertemplate='%{x|%b %d %H:%M}<br>$%{y:,.2f}<extra></extra>'))

    fig.add_trace(go.Scatter(
        x=[chart_dates[-1], future_time], y=[current_price, upper],
        mode='lines', line=dict(color='rgba(100,255,218,0.5)', width=1, dash='dash'),
        showlegend=False, hoverinfo='skip'))
    fig.add_trace(go.Scatter(
        x=[chart_dates[-1], future_time], y=[current_price, lower],
        mode='lines', line=dict(color='rgba(100,255,218,0.5)', width=1, dash='dash'),
        fill='tonexty', fillcolor='rgba(100,255,218,0.12)',
        showlegend=False, hoverinfo='skip'))
    fig.add_trace(go.Scatter(
        x=[future_time, future_time], y=[upper, lower],
        mode='markers+text',
        marker=dict(size=10, color=['#64ffda', '#ff6b6b'], symbol='diamond'),
        text=[f'${upper:,.0f}', f'${lower:,.0f}'],
        textposition=['top center', 'bottom center'],
        textfont=dict(size=11, color=['#64ffda', '#ff6b6b']),
        name='Predicted Range', hovertemplate='%{text}<extra></extra>'))

    fig.update_layout(
        template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(26,26,46,0.8)', height=480,
        margin=dict(l=60, r=40, t=40, b=60),
        xaxis=dict(title='Time (UTC)', gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(title='Price (USD)', gridcolor='rgba(255,255,255,0.05)',
                   tickformat='$,.0f'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        hovermode='x unified')
    st.plotly_chart(fig, width="stretch")

    # --- Model info ---
    with st.expander("⚙️ Model Parameters"):
        p1, p2, p3, p4 = st.columns(4)
        p1.markdown("**Vol Model:** FIGARCH(1,d,1)")
        p2.markdown("**Innovations:** Student-t")
        p3.markdown("**Simulations:** 10,000")
        p4.markdown(f"**Data bars:** {len(prices_live)}")
        st.caption(
            "FIGARCH captures long-memory volatility. Cyber-GBM modulates variance "
            "using rolling entropy, crisis detection, and mean reversion. "
            "Student-t shocks capture crypto's fat tails.")
    st.divider()

    # --- Prediction log ---
    st.markdown("##### 📋 Prediction Log")
    st.caption("Every page load records a prediction. Actuals fill in automatically.")

    if prediction_log:
        display_data = []
        for entry in reversed(prediction_log):
            actual_str = f"${entry['actual']:,.2f}" if entry.get("actual") is not None else "⏳ Pending"
            result = "✅" if entry.get("hit") is True else ("❌" if entry.get("hit") is False else "—")
            display_data.append({
                "Target Time (UTC)": entry.get("target_time_utc", "—"),
                "Lower": f"${entry['lower']:,.2f}",
                "Upper": f"${entry['upper']:,.2f}",
                "Actual": actual_str,
                "Result": result,
                "Predicted At": entry.get("prediction_made_at", "—")[:19],
            })
        df = pd.DataFrame(display_data)
        st.dataframe(df, width="stretch", hide_index=True,
                     height=min(400, 40 + 35 * len(display_data)))

        filled = [e for e in prediction_log if e.get("actual") is not None]
        if filled:
            hits = sum(1 for e in filled if e.get("hit"))
            total = len(filled)
            st.caption(f"Live tracking: {hits}/{total} correct ({hits/total:.0%}) · "
                       f"{len(prediction_log) - total} pending")
    else:
        st.info("No predictions logged yet.")

    st.divider()
    st.caption(
        f"Last updated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC · "
        f"Data: Binance BTCUSDT 1h · Model: FIGARCH + Cyber-GBM + Student-t MC")
    st.caption(
        "⚠️ **Note:** Local prediction log resets on redeploy. "
        "For persistent storage, connect Google Sheets via gspread (see Part C).")


if __name__ == "__main__":
    main()
