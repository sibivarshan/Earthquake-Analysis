import os
import io
import math
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import BallTree
import plotly.express as px
import plotly.graph_objects as go
import folium
from folium.plugins import HeatMap, HeatMapWithTime
from streamlit_folium import st_folium

EARTH_RADIUS_KM = 6371.0088

st.set_page_config(page_title="Earthquake Insight — Spatial • Temporal • Magnitude • Anomalies", layout="wide")

st.markdown('''
<style>
.reportview-container .main .block-container{
    padding-top:1.2rem;
    padding-bottom:2rem;
    max-width: 1300px;
}
h1, h2, h3, h4{
    letter-spacing:0.3px;
}
div.stTabs [data-baseweb="tab-list"] {
  gap: 8px;
}
div.stTabs [data-baseweb="tab"] {
  height: 42px;
  background-color: rgba(255,255,255,0.7);
  border-radius: 12px;
  padding: 6px 16px;
  border: 1px solid rgba(0,0,0,0.08);
}
.section-card{
    border:1px solid rgba(0,0,0,0.08);
    border-radius:20px;
    padding:16px;
    background: rgba(255,255,255,0.6);
    box-shadow: 0 8px 30px rgba(0,0,0,0.05);
}
.metric-pill{
    border-radius: 999px;
    padding: 8px 14px;
    border: 1px solid rgba(0,0,0,0.08);
    display:inline-block;
    margin-right: 10px;
}
</style>
''', unsafe_allow_html=True)

def latlon_to_unitvec(lat_deg, lon_deg):
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    x = np.cos(lat) * np.cos(lon)
    y = np.cos(lat) * np.sin(lon)
    z = np.sin(lat)
    return np.column_stack([x, y, z])

def unitvec_to_latlon(vecs):
    x, y, z = vecs[:, 0], vecs[:, 1], vecs[:, 2]
    hyp = np.sqrt(x**2 + y**2)
    lat = np.degrees(np.arctan2(z, hyp))
    lon = np.degrees(np.arctan2(y, x))
    return np.column_stack([lat, lon])

def auto_choose_k(lat, lon, k_min, k_max):
    X = latlon_to_unitvec(lat, lon)
    rows, best_k, best_score = [], None, -1.0
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init="auto")
        labels = km.fit_predict(X)
        if len(np.unique(labels)) < 2:
            continue
        score = silhouette_score(X, labels, metric="euclidean")
        rows.append({"k": k, "silhouette": score})
        if score > best_score:
            best_score, best_k = score, k
    metrics = pd.DataFrame(rows)
    if best_k is None:
        best_k = max(k_min, 2)
    return int(best_k), metrics

def folium_base(df, lat_col, lon_col):
    lat_c = float(df[lat_col].median())
    lon_c = float(df[lon_col].median())
    return folium.Map(location=[lat_c, lon_c], zoom_start=3, control_scale=True, tiles="OpenStreetMap")

def compute_hotspots(df, lat_col, lon_col, radius_km=100.0, top_n=20):
    coords_rad = np.radians(df[[lat_col, lon_col]].values)
    tree = BallTree(coords_rad, metric="haversine")
    radius_rad = radius_km / EARTH_RADIUS_KM
    ind = tree.query_radius(coords_rad, r=radius_rad, count_only=False)
    counts = np.array([len(i) for i in ind])
    out = df[[lat_col, lon_col]].copy()
    out["local_density_count"] = counts
    agg = (
        out.assign(
            lat_bin=(out[lat_col] / 0.25).round() * 0.25,
            lon_bin=(out[lon_col] / 0.25).round() * 0.25
        )
        .groupby(["lat_bin", "lon_bin"], as_index=False)["local_density_count"]
        .sum()
        .sort_values("local_density_count", ascending=False)
        .head(top_n)
        .rename(columns={"lat_bin": "lat", "lon_bin": "lon"})
    )
    return agg

def energy_from_magnitude(M):
    return 10 ** (1.5 * M + 4.8)

def aki_b_value(magnitudes, mmin=None):
    mags = np.array(magnitudes)
    mags = mags[~np.isnan(mags)]
    if len(mags) < 2:
        return np.nan, np.nan
    if mmin is None:
        mmin = mags.min()
    meanM = mags.mean()
    b = (np.log10(np.e)) / (meanM - mmin + 1e-9)
    sigma_b = 2.30 * (b**2) * np.sqrt((np.var(mags) / (len(mags) * (meanM - mmin + 1e-9)**2)))
    return b, sigma_b

@st.cache_data
def load_csv(file, time_col, lat_col, lon_col, mag_col, depth_col):
    df = pd.read_csv(file, encoding="utf-8", on_bad_lines="skip")
    if time_col in df.columns:
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce", utc=True)
    for c in [lat_col, lon_col, mag_col, depth_col]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[time_col, lat_col, lon_col]).copy()
    df = df[(df[lat_col].between(-90, 90)) & (df[lon_col].between(-180, 180))]
    df = df.reset_index(drop=True)
    return df

st.sidebar.title("⚙️ Controls")
uploaded = st.sidebar.file_uploader("Upload earthquake CSV", type=["csv"])
st.sidebar.markdown("**Columns**")
time_col = st.sidebar.text_input("Time column", "time")
lat_col = st.sidebar.text_input("Latitude column", "latitude")
lon_col = st.sidebar.text_input("Longitude column", "longitude")
mag_col = st.sidebar.text_input("Magnitude column", "mag")
depth_col = st.sidebar.text_input("Depth column", "depth")

st.sidebar.markdown("---")
st.sidebar.subheader("Spatial")
k_choice = st.sidebar.selectbox("K-Means: choose K", ["Auto", "Custom"])
k_custom = st.sidebar.slider("If Custom, select K", min_value=2, max_value=15, value=5)
k_range = st.sidebar.slider("Auto K range", min_value=2, max_value=15, value=(2, 10))
db_eps = st.sidebar.slider("DBSCAN eps (km)", min_value=20, max_value=200, value=80, step=5)
db_min = st.sidebar.slider("DBSCAN min samples", min_value=5, max_value=40, value=12, step=1)
radius_hot = st.sidebar.slider("Hotspot radius (km)", min_value=50, max_value=300, value=100, step=10)

st.sidebar.markdown("---")
st.sidebar.subheader("Temporal")
freq = st.sidebar.selectbox("Time frequency", ["D", "W", "M", "Q", "Y"], index=2)

st.sidebar.markdown("---")
st.sidebar.subheader("Anomaly detection")
z_thresh = st.sidebar.slider("Magnitude outlier z-threshold", min_value=2.0, max_value=4.0, value=2.5, step=0.1)
sigma_k = st.sidebar.slider("Time-series σ threshold", min_value=2.0, max_value=4.0, value=3.0, step=0.1)
roll_window = st.sidebar.slider("Rolling window (periods)", min_value=3, max_value=30, value=8)

st.sidebar.markdown("---")
st.sidebar.info("Tip: For best results, use a dataset with hundreds+ of events.")

st.title("🌍 Earthquake Insight — Spatial • Temporal • Magnitude • Anomalies")

if uploaded is None:
    st.warning("Upload a CSV to begin. A sample dataset is available in the repository.")
    st.stop()

df = load_csv(uploaded, time_col, lat_col, lon_col, mag_col, depth_col)
if df.empty:
    st.error("No valid rows after parsing. Check column names and data quality.")
    st.stop()

with st.container():
    st.subheader("Overview")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"<div class='metric-pill'>Events<br><b>{len(df):,}</b></div>", unsafe_allow_html=True)
    with c2:
        if time_col in df.columns:
            tmin, tmax = df[time_col].min(), df[time_col].max()
            st.markdown(f"<div class='metric-pill'>Time span<br><b>{tmin.date() if pd.notna(tmin) else '-'} → {tmax.date() if pd.notna(tmax) else '-'}</b></div>", unsafe_allow_html=True)
    with c3:
        if mag_col in df.columns and df[mag_col].notna().any():
            st.markdown(f"<div class='metric-pill'>Median Magnitude<br><b>{df[mag_col].median():.2f}</b></div>", unsafe_allow_html=True)
    with c4:
        if depth_col in df.columns and df[depth_col].notna().any():
            st.markdown(f"<div class='metric-pill'>Median Depth (km)<br><b>{df[depth_col].median():.1f}</b></div>", unsafe_allow_html=True)

tabs = st.tabs(["🗺️ Spatial", "⏱️ Temporal", "📏 Magnitude & Depth", "📊 Statistical", "🚨 Anomalies"])

with tabs[0]:
    st.subheader("Earthquake Hotspots & Clusters")
    with st.expander("Heatmap (overall)", expanded=True):
        try:
            m = folium.Map(location=[float(df[lat_col].median()), float(df[lon_col].median())], zoom_start=3, control_scale=True, tiles="CartoDB positron")
            if mag_col in df.columns:
                w = df[mag_col].fillna(0)
                w = (w / w.max()) if w.max() > 0 else np.ones(len(df))
                data = list(zip(df[lat_col], df[lon_col], w))
            else:
                data = list(zip(df[lat_col], df[lon_col]))
            HeatMap(data, radius=12, blur=15, min_opacity=0.2, max_zoom=7).add_to(m)
            st_folium(m, height=500, use_container_width=True)
        except Exception as e:
            st.error(f"Error generating overall heatmap: {str(e)}")

    with st.expander("Heatmap with Time (playback)"):
        if time_col in df.columns and df[time_col].notna().any():
            try:
                dft = df.copy()
                dft["slice"] = dft[time_col].dt.to_period(freq).dt.to_timestamp()
                data, labels = [], []
                # Global magnitude max for consistent weighting across time slices
                global_mag_max = df[mag_col].max() if mag_col in df.columns and df[mag_col].notna().any() else 1
                for t, g in dft.groupby("slice"):
                    if len(g) == 0:
                        continue  # Skip empty groups
                    if mag_col in g.columns:
                        w = g[mag_col].fillna(0) / global_mag_max if global_mag_max > 0 else np.ones(len(g))
                        frame = g[[lat_col, lon_col]].assign(weight=w).values.tolist()
                    else:
                        frame = g[[lat_col, lon_col]].values.tolist()
                    data.append(frame)
                    labels.append(str(pd.to_datetime(t).date()))
                st.write(f"Debug: Number of time slices: {len(data)}")
                if data:
                    st.write(f"Debug: Sample data from first slice: {data[0][:3] if len(data[0]) > 0 else 'Empty'}")
                    m2 = folium.Map(location=[float(df[lat_col].median()), float(df[lon_col].median())], zoom_start=3, control_scale=True, tiles="CartoDB positron")
                    # Removed unsupported 'max_zoom' argument
                    HeatMapWithTime(
                        data,
                        index=labels,
                        radius=12,
                        auto_play=False,
                        max_opacity=0.8,
                        min_opacity=0.2,
                        blur=15
                    ).add_to(m2)
                    st_folium(m2, height=500, use_container_width=True)
                else:
                    st.info("No valid time slices for heatmap playback.")
            except Exception as e:
                st.error(f"Error generating time-based heatmap: {str(e)}")
        else:
            st.info("Time column missing or unparsable; skipping time heatmap.")

    st.markdown("### Clustering")
    if len(df) >= 2:
        if k_choice == "Auto":
            best_k, metrics = auto_choose_k(df[lat_col].values, df[lon_col].values, k_range[0], k_range[1])
            k_use = best_k
            st.caption(f"Auto-selected K = **{best_k}** via silhouette in range {k_range}.")
            if not metrics.empty:
                fig = px.line(metrics, x="k", y="silhouette", markers=True, title="Silhouette vs K")
                st.plotly_chart(fig, use_container_width=True)
        else:
            k_use = k_custom

        X = latlon_to_unitvec(df[lat_col].values, df[lon_col].values)
        if len(df) >= k_use:
            km = KMeans(n_clusters=k_use, random_state=42, n_init="auto")
            labels = km.fit_predict(X)
            centers = unitvec_to_latlon(km.cluster_centers_)
            df_k = df.copy()
            df_k["cluster_kmeans"] = labels
            m3 = folium_base(df_k, lat_col, lon_col)
            for k in sorted(np.unique(labels)):
                group = folium.FeatureGroup(name=f"KMeans Cluster {k}")
                sub = df_k[df_k["cluster_kmeans"] == k]
                for _, r in sub.iterrows():
                    folium.CircleMarker(location=[r[lat_col], r[lon_col]], radius=3, fill=True, opacity=0.6).add_to(group)
                clat, clon = centers[k]
                folium.Marker(location=[clat, clon], tooltip=f"Center {k}", icon=folium.Icon()).add_to(group)
                group.add_to(m3)
            folium.LayerControl().add_to(m3)
            st_folium(m3, height=520, use_container_width=True)

        st.caption("DBSCAN (Haversine) — captures arbitrary-shaped clusters and variable densities.")
        X_rad = np.radians(df[[lat_col, lon_col]].values)
        eps = db_eps / EARTH_RADIUS_KM
        db = DBSCAN(eps=eps, min_samples=db_min, metric="haversine")
        db_labels = db.fit_predict(X_rad)
        df_db = df.copy()
        df_db["cluster_dbscan"] = db_labels
        m4 = folium_base(df_db, lat_col, lon_col)
        for k in sorted(np.unique(db_labels)):
            name = "Noise (-1)" if k == -1 else f"DBSCAN Cluster {k}"
            group = folium.FeatureGroup(name=name)
            sub = df_db[df_db["cluster_dbscan"] == k]
            for _, r in sub.iterrows():
                folium.CircleMarker(location=[r[lat_col], r[lon_col]], radius=3, fill=True, opacity=0.6).add_to(group)
            group.add_to(m4)
        folium.LayerControl().add_to(m4)
        st_folium(m4, height=520, use_container_width=True)

        st.markdown("### Top Hotspots (local neighbor density)")
        hot = compute_hotspots(df, lat_col, lon_col, radius_km=radius_hot, top_n=20)
        st.dataframe(hot, use_container_width=True)
    else:
        st.info("Need at least 2 events for clustering.")

with tabs[1]:
    st.subheader("Trends & Seasonality")
    if time_col in df.columns and df[time_col].notna().any():
        g = df.groupby(pd.Grouper(key=time_col, freq= freq)).size().rename("count").reset_index()
        fig = px.line(g, x=time_col, y="count", markers=True, title=f"Event frequency over time ({freq})")
        st.plotly_chart(fig, use_container_width=True)
        df["month"] = df[time_col].dt.month
        seas = df.groupby("month").size().rename("count").reset_index()
        fig2 = px.bar(seas, x="month", y="count", title="Seasonality by month (all years)")
        fig2.update_xaxes(dtick=1)
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Time column missing or unparsable; skipping temporal analysis.")

with tabs[2]:
    st.subheader("Magnitude vs Depth")
    if mag_col in df.columns and depth_col in df.columns and df[mag_col].notna().any() and df[depth_col].notna().any():
        fig = px.scatter(df, x=depth_col, y=mag_col, trendline="ols", labels={depth_col:"Depth (km)", mag_col:"Magnitude"}, title="Magnitude vs Depth (with trendline)")
        st.plotly_chart(fig, use_container_width=True)
        corr = df[[mag_col, depth_col]].corr().iloc[0,1]
        st.metric("Correlation (Pearson)", f"{corr:.3f}")
        df["energy_j"] = df[mag_col].apply(lambda M: 10 ** (1.5 * M + 4.8))
        total_E = df["energy_j"].sum()
        st.caption(f"Approx. total seismic energy released: **{total_E:.2e} J**")
    else:
        st.info("Need both magnitude and depth columns for this section.")

with tabs[3]:
    st.subheader("Distribution & Gutenberg–Richter")
    if mag_col in df.columns and df[mag_col].notna().any():
        fig = px.histogram(df, x=mag_col, nbins=30, title="Magnitude distribution (histogram)")
        st.plotly_chart(fig, use_container_width=True)
        mags = df[mag_col].dropna().values
        mags_sorted = np.sort(mags)
        cdf = np.arange(1, len(mags_sorted)+1) / len(mags_sorted)
        fig_cdf = go.Figure()
        fig_cdf.add_trace(go.Scatter(x=mags_sorted, y=cdf, mode="lines+markers"))
        fig_cdf.update_layout(title="Magnitude cumulative distribution", xaxis_title="Magnitude", yaxis_title="CDF")
        st.plotly_chart(fig_cdf, use_container_width=True)
        if len(mags_sorted) > 1:
            mmin = float(np.nanmin(mags_sorted))
            meanM = float(np.nanmean(mags_sorted))
            b = (np.log10(np.e)) / (meanM - mmin + 1e-9)
            st.markdown(f"**Gutenberg–Richter b-value:** {b:.3f} (Aki's method, simple)")
    else:
        st.info("Magnitude column missing; add it to enable stats.")

with tabs[4]:
    st.subheader("Outliers & Rate Anomalies")
    if mag_col in df.columns and df[mag_col].notna().any():
        m = df[mag_col].dropna()
        z = (m - m.mean()) / (m.std(ddof=0) + 1e-9)
        df_out = df.loc[m.index].copy()
        df_out["z_mag"] = z
        outliers = df_out[np.abs(df_out["z_mag"]) >= z_thresh]
        st.markdown(f"**Outlier events (|z| ≥ {z_thresh}):** {len(outliers)}")
        st.dataframe(outliers[[time_col, lat_col, lon_col, mag_col, "z_mag"]].sort_values("z_mag", ascending=False), use_container_width=True)
        if len(outliers) > 0:
            figo = px.scatter(outliers, x=lon_col, y=lat_col, size=mag_col, color="z_mag", title="Spatial view of magnitude outliers")
            st.plotly_chart(figo, use_container_width=True)
    else:
        st.info("Need magnitude column for magnitude-based outliers.")

    if time_col in df.columns and df[time_col].notna().any():
        gg = df.groupby(pd.Grouper(key=time_col, freq=freq)).size().rename("count").reset_index()
        gg["roll_mean"] = gg["count"].rolling(roll_window, min_periods=max(2, roll_window//2)).mean()
        gg["roll_std"] = gg["count"].rolling(roll_window, min_periods=max(2, roll_window//2)).std(ddof=0)
        gg["upper"] = gg["roll_mean"] + sigma_k * gg["roll_std"]
        gg["lower"] = (gg["roll_mean"] - sigma_k * gg["roll_std"]).clip(lower=0)
        gg["anomaly"] = (gg["count"] > gg["upper"]) | (gg["count"] < gg["lower"])
        import plotly.graph_objects as go
        figt = go.Figure()
        figt.add_trace(go.Scatter(x=gg[time_col], y=gg["count"], mode="lines+markers", name="count"))
        figt.add_trace(go.Scatter(x=gg[time_col], y=gg["upper"], mode="lines", name="upper", line=dict(dash="dash")))
        figt.add_trace(go.Scatter(x=gg[time_col], y=gg["lower"], mode="lines", name="lower", line=dict(dash="dash")))
        an = gg[gg["anomaly"]]
        figt.add_trace(go.Scatter(x=an[time_col], y=an["count"], mode="markers", name="anomaly", marker=dict(size=10, symbol="diamond")))
        figt.update_layout(title=f"Time-series anomaly bands (±{sigma_k}σ), window={roll_window}", xaxis_title="Time", yaxis_title="Events")
        st.plotly_chart(figt, use_container_width=True)
    else:
        st.info("Time column missing; skipping time-series anomalies.")
