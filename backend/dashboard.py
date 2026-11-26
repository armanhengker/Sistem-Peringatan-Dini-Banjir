from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from kecamatan import evaluate_kecamatan_status, load_kecamatan_data
from parser import TideDataParser
from predict import TidePredictor
from scraper import SRGITideScraper
from train import TideModelTrainer

st.set_page_config(
    page_title="Prediksi Pasang Surut & Rob per Kecamatan — Kota Semarang",
    page_icon="🌊",
    layout="wide",
)

st.title("🌊 Dashboard Prediksi Pasang Surut & Potensi Rob — Per Kecamatan Kota Semarang")
st.caption("Referensi Sensor: Stasiun Tanjung Mas (SMRG) — SRGI BIG | Model: XGBoost Time-Series | Datum: MSL")


def retrain_smrg_pipeline() -> None:
    scraper = SRGITideScraper(station="SMRG")
    scraper.fetch_access_token()
    scraper.scrape_realtime()

    start_date = (datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d")
    end_date = (datetime.now() + timedelta(days=3)).strftime("%Y-%m-%d")
    scraper.scrape_harmonic(start_date=start_date, end_date=end_date, interval_minutes=60)

    parser = TideDataParser()
    parser.build_features(station="SMRG", forecast_horizon_hours=1)

    trainer = TideModelTrainer()
    trainer.train(station="SMRG", test_ratio=0.2)


# Muat data 16 kecamatan
kec_list = load_kecamatan_data()
df_kec = pd.DataFrame(kec_list)

# Sidebar Navigasi Kecamatan & Parameter
with st.sidebar:
    st.header("📍 Pilih Wilayah Kecamatan")

    zona_options = ["Semua Zona"] + list(df_kec["zona"].unique())
    selected_zona = st.selectbox("Filter Zona Topografi", options=zona_options, index=0)

    filtered_kec = (
        df_kec if selected_zona == "Semua Zona"
        else df_kec[df_kec["zona"] == selected_zona]
    ).copy()

    kec_names = filtered_kec["kecamatan"].tolist()
    default_idx = kec_names.index("Semarang Utara") if "Semarang Utara" in kec_names else 0
    selected_kec_name = st.selectbox("Kecamatan", options=kec_names, index=default_idx)

    kec_info = df_kec[df_kec["kecamatan"] == selected_kec_name].iloc[0].to_dict()

    st.divider()
    st.header("⚙️ Kalibrasi & Horizon")
    hours_ahead = st.slider("Horizon Prediksi (Jam)", min_value=6, max_value=72, value=24, step=6)

    # Izinkan penyesuaian parameter lokal kecamatan secara interaktif
    local_offset = st.number_input(
        "Koreksi Elevasi/Subsidence Lokal (m)",
        min_value=-1.00,
        max_value=1.00,
        value=float(kec_info["offset_m"]),
        step=0.01,
        format="%.2f",
    )
    ambang_waspada = st.slider(
        "Ambang Waspada Kecamatan (m MSL)",
        min_value=0.10,
        max_value=1.00,
        value=float(kec_info["ambang_waspada"]),
        step=0.02,
    )
    ambang_siaga = st.slider(
        "Ambang Siaga Rob Kecamatan (m MSL)",
        min_value=0.15,
        max_value=1.20,
        value=float(kec_info["ambang_siaga"]),
        step=0.02,
    )

    st.divider()
    refresh_btn = st.button("🔄 Refresh Data SRGI Terbaru", use_container_width=True)
    retrain_btn = st.button("🧠 Latih Ulang Model SMRG", use_container_width=True)

if retrain_btn or not Path("models/xgb_pasut_smrg.joblib").exists():
    with st.status("Memproses data & melatih model XGBoost Stasiun SMRG...", expanded=True) as status:
        retrain_smrg_pipeline()
        status.update(label="Model SMRG siap digunakan!", state="complete", expanded=False)
    st.rerun()

# Jalankan prediksi dasar dari model SMRG
try:
    predictor = TidePredictor(station="SMRG")
    df_history, df_forecast_base = predictor.forecast(
        hours_ahead=hours_ahead,
        refresh=refresh_btn,
        alert_threshold=ambang_siaga,
    )
except Exception as exc:
    st.error(f"Gagal memuat model/data prediksi: {exc}")
    st.stop()

# Hitung proyeksi muka air efektif & status khusus kecamatan terpilih
df_forecast = df_forecast_base.copy()
df_forecast["effective_wl"] = (df_forecast["predicted_wl"] + local_offset).round(4)
df_forecast["status_kecamatan"] = df_forecast["effective_wl"].apply(
    lambda val: evaluate_kecamatan_status(val, waspada=ambang_waspada, siaga=ambang_siaga)
)

# Hitung ringkasan puncak risiko seluruh 16 kecamatan untuk peta & perbandingan
peak_base_wl = float(df_forecast_base["predicted_wl"].max())
peak_base_time = df_forecast_base.loc[df_forecast_base["predicted_wl"].idxmax(), "timestamp"]

all_kec_rows = []
for _, row in df_kec.iterrows():
    off = local_offset if row["kecamatan"] == selected_kec_name else float(row["offset_m"])
    wsp = ambang_waspada if row["kecamatan"] == selected_kec_name else float(row["ambang_waspada"])
    sga = ambang_siaga if row["kecamatan"] == selected_kec_name else float(row["ambang_siaga"])

    eff_peak = round(peak_base_wl + off, 3)
    st_kec = evaluate_kecamatan_status(eff_peak, waspada=wsp, siaga=sga)
    all_kec_rows.append({
        "Kecamatan": row["kecamatan"],
        "Zona": row["zona"],
        "lat": row["lat"],
        "lon": row["lon"],
        "Offset (m)": off,
        "Puncak Efektif (m)": eff_peak,
        "Ambang Waspada (m)": wsp,
        "Ambang Siaga (m)": sga,
        "Status Puncak": st_kec,
    })
df_all_kec = pd.DataFrame(all_kec_rows)

# Peta Interaktif Kota Semarang menggunakan go.Scattermap (Plotly 6+)
with st.expander("🗺️ Peta Sebaran Risiko Pasang / Rob per Kecamatan (Kota Semarang)", expanded=True):
    fig_map = go.Figure()

    status_colors = {
        "Aman": "#00cc96",
        "Waspada": "#ffa15a",
        "Siaga Rob": "#ef553b",
    }

    for status_label, color_hex in status_colors.items():
        sub = df_all_kec[df_all_kec["Status Puncak"] == status_label]
        if sub.empty:
            continue
        fig_map.add_trace(
            go.Scattermap(
                lat=sub["lat"],
                lon=sub["lon"],
                mode="markers+text",
                marker=dict(size=14, color=color_hex, opacity=0.9),
                text=sub["Kecamatan"],
                textposition="top center",
                hovertext=sub.apply(
                    lambda r: (
                        f"<b>Kec. {r['Kecamatan']}</b> ({r['Zona']})<br>"
                        f"Puncak Efektif: <b>{r['Puncak Efektif (m)']:.3f} m</b><br>"
                        f"Ambang Waspada/Siaga: {r['Ambang Waspada (m)']:.2f} / {r['Ambang Siaga (m)']:.2f} m<br>"
                        f"Status: <b>{r['Status Puncak']}</b>"
                    ),
                    axis=1,
                ),
                hoverinfo="text",
                name=f"Status: {status_label}",
            )
        )

    # Titik Stasiun Sensor Fisik SMRG Tanjung Mas
    fig_map.add_trace(
        go.Scattermap(
            lat=[-6.94773],
            lon=[110.42004],
            mode="markers",
            marker=dict(size=16, color="#1f77b4"),
            hovertext=[f"<b>Sensor Pasut BIG (SMRG)</b><br>Tanjung Mas, Semarang Utara<br>Puncak Dasar: {peak_base_wl:.3f} m MSL"],
            hoverinfo="text",
            name="Sensor Utama SMRG (Tanjung Mas)",
        )
    )

    fig_map.update_layout(
        map=dict(
            style="open-street-map",
            center=dict(lat=kec_info["lat"], lon=kec_info["lon"]),
            zoom=11.3,
        ),
        height=390,
        margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255,255,255,0.88)",
        ),
    )
    st.plotly_chart(fig_map, use_container_width=True)

# Detail Kecamatan Terpilih
st.subheader(f"📌 Analisis Prediksi: Kecamatan {selected_kec_name} ({kec_info['zona']})")
st.caption(f"Karakteristik Wilayah: {kec_info['keterangan']}")

next_eff_wl = float(df_forecast["effective_wl"].iloc[0])
curr_eff_wl = float(df_history["water_level"].iloc[-1] + local_offset)
peak_kec_row = df_forecast.loc[df_forecast["effective_wl"].idxmax()]
min_kec_row = df_forecast.loc[df_forecast["effective_wl"].idxmin()]
mae_cm = predictor.metrics.get("mae", 0.0) * 100

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Elevasi Efektif +1 Jam", f"{next_eff_wl:.3f} m", f"{next_eff_wl - curr_eff_wl:+.3f} m")
c2.metric(
    f"Puncak Lokal ({hours_ahead}j)",
    f"{peak_kec_row['effective_wl']:.3f} m",
    peak_kec_row["timestamp"].strftime("%d %b %H:%M WIB"),
)
c3.metric(
    f"Surut Terendah ({hours_ahead}j)",
    f"{min_kec_row['effective_wl']:.3f} m",
    min_kec_row["timestamp"].strftime("%d %b %H:%M WIB"),
)
c4.metric("Status Puncak Kecamatan", peak_kec_row["status_kecamatan"], f"Siaga ≥ {ambang_siaga:.2f} m")
c5.metric("Akurasi Model SMRG", f"MAE {mae_cm:.2f} cm", f"Offset: {local_offset:+.2f} m")

# Banner Peringatan Dini per Kecamatan
siaga_events = df_forecast[df_forecast["status_kecamatan"] == "Siaga Rob"]
waspada_events = df_forecast[df_forecast["status_kecamatan"] == "Waspada"]

if not siaga_events.empty:
    t_start = siaga_events["timestamp"].iloc[0].strftime("%d %b %Y %H:%M WIB")
    st.error(
        f"**SIAGA ROB — Kecamatan {selected_kec_name}:** Elevasi efektif diprediksi mencapai "
        f"**{peak_kec_row['effective_wl']:.3f} m** (melewati ambang siaga {ambang_siaga:.2f} m) mulai **{t_start}**."
    )
elif not waspada_events.empty:
    t_start = waspada_events["timestamp"].iloc[0].strftime("%d %b %Y %H:%M WIB")
    st.warning(
        f"**WASPADA PASANG TINGGI — Kecamatan {selected_kec_name}:** Elevasi efektif mencapai "
        f"**{peak_kec_row['effective_wl']:.3f} m** (melewati ambang waspada {ambang_waspada:.2f} m) mulai **{t_start}**."
    )
else:
    st.success(
        f"**AMAN — Kecamatan {selected_kec_name}:** Prediksi elevasi efektif dalam {hours_ahead} jam ke depan "
        f"berada di bawah ambang waspada ({ambang_waspada:.2f} m MSL)."
    )

# Tabs Grafik, Perbandingan 16 Kecamatan, dan Tabel
tab1, tab2, tab3 = st.tabs([
    f"📈 Grafik Prediksi Kec. {selected_kec_name}",
    "🏘️ Rekap & Perbandingan 16 Kecamatan",
    "📋 Tabel Per Jam & Unduh CSV",
])

with tab1:
    fig = go.Figure()

    hist_eff = df_history["water_level"] + local_offset
    fig.add_trace(
        go.Scatter(
            x=df_history["timestamp"],
            y=hist_eff,
            mode="lines",
            name="Historis Efektif (48 Jam Terakhir)",
            line=dict(color="#1f77b4", width=2.5),
        )
    )

    bridge_df = pd.concat([
        pd.DataFrame({"timestamp": [df_history["timestamp"].iloc[-1]], "effective_wl": [hist_eff.iloc[-1]]}),
        df_forecast[["timestamp", "effective_wl"]],
    ])
    fig.add_trace(
        go.Scatter(
            x=bridge_df["timestamp"],
            y=bridge_df["effective_wl"],
            mode="lines+markers",
            name=f"Prediksi Kec. {selected_kec_name}",
            line=dict(color="#ff7f0e", width=2.5, dash="dash"),
            marker=dict(size=5),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df_forecast["timestamp"],
            y=df_forecast["predicted_wl"],
            mode="lines",
            name="Prediksi Dasar Stasiun SMRG",
            line=dict(color="#7f7f7f", width=1.5, dash="dot"),
        )
    )

    fig.add_hline(y=ambang_waspada, line_dash="dash", line_color="orange", annotation_text=f"Waspada ({ambang_waspada:.2f} m)")
    fig.add_hline(y=ambang_siaga, line_dash="dash", line_color="red", annotation_text=f"Siaga Rob ({ambang_siaga:.2f} m)")

    fig.update_layout(
        xaxis_title="Waktu (WIB)",
        yaxis_title="Tinggi Muka Air Efektif (meter MSL)",
        hovermode="x unified",
        height=430,
        margin=dict(l=20, r=20, t=30, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.markdown(f"**Ringkasan Status Puncak pada {peak_base_time.strftime('%d %b %Y %H:%M WIB')} (Puncak SMRG: {peak_base_wl:.3f} m MSL)**")

    fig_bar = go.Figure()
    bar_colors = [status_colors.get(s, "#636efa") for s in df_all_kec["Status Puncak"]]
    fig_bar.add_trace(
        go.Bar(
            x=df_all_kec["Kecamatan"],
            y=df_all_kec["Puncak Efektif (m)"],
            marker_color=bar_colors,
            text=df_all_kec["Status Puncak"],
            textposition="outside",
        )
    )
    fig_bar.update_layout(
        yaxis_title="Elevasi Efektif Puncak (m MSL)",
        xaxis_tickangle=-35,
        height=380,
        margin=dict(l=20, r=20, t=20, b=60),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    st.dataframe(
        df_all_kec.drop(columns=["lat", "lon"]),
        use_container_width=True,
        hide_index=True,
    )

with tab3:
    out_df = df_forecast[["timestamp", "horizon_hour", "predicted_wl", "effective_wl", "status_kecamatan"]].copy()
    out_df.columns = ["Waktu (WIB)", "Jam Ke-", "Prediksi SMRG (m)", f"Elevasi Kec. {selected_kec_name} (m)", "Status"]
    out_df["Waktu (WIB)"] = out_df["Waktu (WIB)"].dt.strftime("%Y-%m-%d %H:%M")

    st.dataframe(out_df, use_container_width=True, hide_index=True)

    csv_bytes = out_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"⬇️ Unduh Prediksi Kec. {selected_kec_name} (.CSV)",
        data=csv_bytes,
        file_name=f"prediksi_rob_{selected_kec_name.lower().replace(' ', '_')}_{hours_ahead}h.csv",
        mime="text/csv",
    )
