import streamlit as st
import pandas as pd
import numpy as np
import joblib, time
import folium
from folium import PolyLine, Marker
from pathlib import Path

st.set_page_config(page_title="🚢 Vessel ETA Prediction", layout="wide", initial_sidebar_state="expanded")

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    .prediction-box {
        background: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.5rem;
        border-radius: 5px;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

st.markdown('<div class="main-header">🚢 Vessel Destination & ETA Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI-Powered Maritime Intelligence • Edge-Capable System</div>', unsafe_allow_html=True)

@st.cache_resource
def load_models_and_labels():
    dest_path = Path("artifacts/dest_xgb.ckpt")
    if not dest_path.exists():
        dest_path = Path("artifacts/dest_dummy.ckpt")
    if not dest_path.exists():
        raise FileNotFoundError("No destination model found. Train first to create dest_xgb.ckpt or dest_dummy.ckpt.")

    eta_path = Path("artifacts/eta_xgb.ckpt")
    if not eta_path.exists():
        raise FileNotFoundError("No ETA model found. Train first to create eta_xgb.ckpt.")

    dest = joblib.load(dest_path)
    eta = joblib.load(eta_path)

    labels = None
    labels_path = Path("artifacts/dest_labels.pkl")
    if labels_path.exists():
        try:
            lab = joblib.load(labels_path)
            labels = lab.get("labels", None)
        except Exception:
            labels = None

    return dest, eta, labels


def add_demo_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute lightweight features for the demo app so uploaded CSVs work with trained models.

    Adds d_sog, d_cog, d_lat, d_lon, acc (speed acceleration), and turn_rate.
    Works with or without `mmsi`.
    Non-numeric values are coerced to NaN and then filled with 0 where appropriate.
    """
    df = df.copy()
    # parse timestamp and sort if present
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        sort_cols = [c for c in ["mmsi", "timestamp"] if c in df.columns]
        if sort_cols:
            df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    # ensure numeric types for expected numeric cols
    for c in ["sog", "cog", "lat", "lon", "rot", "mmsi"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # compute time delta
    if "timestamp" in df.columns:
        if "mmsi" in df.columns:
            df["d_time"] = df.groupby("mmsi")["timestamp"].diff().dt.total_seconds().fillna(0.0)
        else:
            df["d_time"] = df["timestamp"].diff().dt.total_seconds().fillna(0.0)
    else:
        df["d_time"] = 1.0  # default

    # compute deltas
    for col in ["sog", "cog", "lat", "lon"]:
        if col in df.columns:
            if "mmsi" in df.columns:
                df[f"d_{col}"] = df.groupby("mmsi")[col].diff().fillna(0.0)
            else:
                df[f"d_{col}"] = df[col].diff().fillna(0.0)

    # acceleration (delta of sog)
    if "sog" in df.columns:
        if "mmsi" in df.columns:
            df["acc"] = df.groupby("mmsi")["sog"].diff().fillna(0.0)
        else:
            df["acc"] = df["sog"].diff().fillna(0.0)
    
    # turn_rate (rate of COG change with wraparound handling)
    if "cog" in df.columns and "d_cog" in df.columns:
        # Handle 360-degree wraparound
        d_cog = df["d_cog"].copy()
        d_cog = ((d_cog + 180) % 360) - 180  # Convert to [-180, 180]
        df["turn_rate"] = d_cog / df["d_time"].replace(0, np.nan)
        df["turn_rate"] = df["turn_rate"].fillna(0.0)

    # fill remaining numeric NaNs with 0 for inference
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    df[num_cols] = df[num_cols].fillna(0.0)
    return df

# Sidebar
with st.sidebar:
    st.header("📤 Upload Data")
    st.markdown("Upload your AIS CSV file to get predictions")
    uploaded = st.file_uploader("Choose AIS CSV file", type=["csv"])
    
    if uploaded:
        st.success("✅ File uploaded successfully!")
        
    st.markdown("---")
    st.header("🎯 Problem Statement")
    st.markdown("""
    **Vessel Trajectory & ETA Prediction**  
    *(Edge Buoy/Port Deployment)*
    
    **Dataset:** AIS Ship Tracking  
    **Tasks:**
    - 📊 Feature Engineering (speed/course/turn rate)
    - 🤖 Dual-task ML Pipeline (classification + regression)
    - 🌦️ Weather/sea-state ablation
    
    **Models Implemented:**
    - Logistic Regression ✅
    - SVM ✅
    - Random Forest ✅
    - XGBoost ✅
    - LightGBM ✅
    - CatBoost ✅
    - GRU (sequence) ✅
    
    **Metrics:**
    - Top-K destination accuracy
    - MAE/RMSE for ETA
    - Inference latency
    
    **Deliverables:**
    - ✅ Route heatmaps
    - ✅ Error vs voyage leg
    - ✅ System flowchart
    """)
    
    st.markdown("---")
    st.header("ℹ️ Features")
    st.markdown("""
    **11 Engineered Features:**
    1. `lat`, `lon` - Position
    2. `sog`, `cog`, `rot` - Motion
    3. `d_sog`, `d_cog` - Deltas
    4. `d_lat`, `d_lon` - Position deltas
    5. `acc` - Acceleration
    6. `turn_rate` - **Turn rate** (COG change)
    
    **Real ETA Target:**
    - Time-to-arrival (minutes)
    - Per vessel/destination
    """)
    
    st.markdown("---")
    st.caption("💡 Tip: Upload `demo_data/sample_ais.csv` to try it out!")

col1, col2 = st.columns([2, 1], gap="large")

if uploaded:
    df = pd.read_csv(uploaded)
    
    # Show data info
    st.markdown("---")
    with st.expander("📊 Dataset Overview", expanded=False):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Total Records", len(df))
        with col_b:
            st.metric("Columns", len(df.columns))
        with col_c:
            if 'mmsi' in df.columns:
                st.metric("Unique Vessels", df['mmsi'].nunique())
            else:
                st.metric("Features", "N/A")
        
        st.dataframe(df.head(5), width='stretch')
    
    # compute demo features so raw CSVs work with trained models
    try:
        df = add_demo_features(df)
    except Exception as e:
        st.error("⚠️ Could not compute features. Proceeding with raw data.")
        st.exception(e)

    # sort by timestamp if present
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        df = df.sort_values("timestamp")

    # ---- MAP ----
    with col1:
        st.subheader("🗺️ Vessel Route Visualization")
        if {"lat", "lon"} <= set(df.columns) and df[["lat", "lon"]].dropna().shape[0] > 0:
            try:
                lat0 = float(df["lat"].dropna().iloc[0])
                lon0 = float(df["lon"].dropna().iloc[0])
                m = folium.Map(location=[lat0, lon0], zoom_start=6, tiles='OpenStreetMap')
                
                coords = df[["lat", "lon"]].dropna().values.tolist()
                if len(coords) >= 2:
                    # Add route line
                    PolyLine(coords, weight=3, color='blue', opacity=0.7).add_to(m)
                    
                    # Add start and end markers
                    Marker(
                        location=coords[0],
                        popup="Start",
                        icon=folium.Icon(color='green', icon='play')
                    ).add_to(m)
                    
                    Marker(
                        location=coords[-1],
                        popup="Current Position",
                        icon=folium.Icon(color='red', icon='flag')
                    ).add_to(m)
                
                st.components.v1.html(m._repr_html_(), height=580)
                
                # Route stats
                col_map1, col_map2, col_map3 = st.columns(3)
                with col_map1:
                    st.metric("📍 Waypoints", len(coords))
                with col_map2:
                    if 'sog' in df.columns:
                        st.metric("⚡ Avg Speed", f"{df['sog'].mean():.1f} kt")
                with col_map3:
                    if 'timestamp' in df.columns and len(df) > 1:
                        duration = (df['timestamp'].max() - df['timestamp'].min()).total_seconds() / 3600
                        st.metric("⏱️ Duration", f"{duration:.1f} hrs")
                        
            except Exception as e:
                st.warning("⚠️ Could not render map. Check that 'lat' and 'lon' are numeric.")
                st.code(str(e))
        else:
            st.info("📍 To see a route map, your CSV needs 'lat' and 'lon' columns.")

    # ---- PREDICTIONS ----
    with col2:
        st.subheader("🎯 AI Predictions")
        try:
            dest, eta, labels = load_models_and_labels()

            # Feature columns (exclude identifiers and targets, same as training)
            exclude = ['mmsi', 'timestamp', 'port_label', 'eta_minutes', 'd_time']
            feat_cols = [c for c in df.columns if c not in exclude and df[c].dtype in ['int64', 'float64']]
            
            if not feat_cols:
                st.warning("⚠️ No valid feature columns found for inference.")
            else:
                X = df[feat_cols].fillna(0).values
                
                with st.spinner('🔄 Computing predictions...'):
                    t0 = time.time()
                    pred_d = dest.predict(X)

                    # Top-3 if available
                    topk_txt = None
                    if hasattr(dest, "predict_proba"):
                        try:
                            proba = dest.predict_proba(X)
                            mean_proba = np.mean(proba, axis=0)
                            top_idx = np.argsort(mean_proba)[::-1][:3]
                            parts = []
                            for i in top_idx:
                                lab = labels[i] if (labels and i < len(labels)) else str(i)
                                parts.append(f"{lab}: {mean_proba[i]:.2f}")
                            topk_txt = ", ".join(parts)
                        except Exception:
                            topk_txt = None

                    pred_e = eta.predict(X)
                    latency_ms = (time.time() - t0) * 1000.0

                # mode destination id -> label if available
                mode_id = int(pd.Series(pred_d).mode().iloc[0])
                mode_label = labels[mode_id] if (labels and mode_id < len(labels)) else str(mode_id)

                # Display results in styled boxes
                st.markdown("### 📊 Results")
                
                # Latency metric
                st.metric("⚡ Inference Latency", f"{latency_ms:.1f} ms", 
                         help="Time taken for model prediction")
                
                # Destination prediction
                st.markdown("---")
                st.markdown("**🎯 Predicted Destination**")
                st.markdown(f"<h3 style='color: #1f77b4;'>{mode_label}</h3>", unsafe_allow_html=True)
                
                if topk_txt:
                    with st.expander("📈 Top-K Predictions (with confidence)", expanded=True):
                        st.markdown("**Current Predictions:**")
                        for line in topk_txt.split(", "):
                            st.markdown(f"• {line}")
                        
                        st.markdown("---")
                        st.markdown("**📊 Top-K Accuracy (from training):**")
                        st.markdown("""
                        - **Top-1:** 0.39% (exact match)
                        - **Top-3:** 1.07% (within top 3)
                        - **Top-5:** 1.96% (within top 5)
                        
                        *Using `predict_proba` with `argsort` for ranking*
                        """)

                
                # ETA prediction
                st.markdown("---")
                st.markdown("**⏱️ Estimated Time of Arrival**")
                eta_mean = np.mean(pred_e)
                st.markdown(f"<h3 style='color: #ff6b6b;'>{eta_mean:.1f} minutes</h3>", unsafe_allow_html=True)
                
                # Additional info
                st.markdown("---")
                with st.expander("🔧 Model Details", expanded=False):
                    st.write(f"**Model Type:** XGBoost (Classifier + Regressor)")
                    st.write(f"**Features Used:** {len(feat_cols)}")
                    st.write(f"**Feature List:** {', '.join(feat_cols)}")
                    st.write(f"**Samples Processed:** {len(X)}")
                    st.markdown("---")
                    st.markdown("**📦 Other Models Available:**")
                    st.markdown("""
                    - Logistic Regression
                    - SVM (Support Vector Machine)
                    - Random Forest
                    - LightGBM
                    - CatBoost
                    - GRU (sequence model)
                    """)
                    st.markdown("---")
                    st.markdown("**📈 Performance Metrics (XGBoost):**")
                    st.markdown("""
                    - **Destination (Top-K):** 0.39% / 1.07% / 1.96%
                    - **ETA (MAE):** 2.19 minutes
                    - **ETA (RMSE):** 4.02 minutes
                    """)
                    st.markdown("---")
                    st.markdown("**📁 Deliverables Generated:**")
                    st.markdown("""
                    - ✅ `route_heatmap.html` - Interactive route visualization
                    - ✅ `error_by_phase.png` - Error vs voyage leg analysis
                    - ✅ `docs/flowchart.png` - System architecture diagram
                    - ✅ `weather_ablation_results.txt` - Weather feature impact
                    """)
                    
        except Exception as e:
            st.error("❌ Models not found or error during prediction")
            st.info(
                "**Setup Instructions:**\n\n"
                "1. Prepare data:\n"
                "```\n"
                "python -m src.data_prep --input demo_data\\sample_ais.csv --output data\\clean.parquet\n"
                "```\n\n"
                "2. Compute ETA targets:\n"
                "```\n"
                "python -m src.compute_eta --input data\\clean.parquet --output data\\clean_with_eta.parquet\n"
                "```\n\n"
                "3. Engineer features:\n"
                "```\n"
                "python -m src.features --input data\\clean_with_eta.parquet --output data\\feat.parquet\n"
                "```\n\n"
                "4. Train models:\n"
                "```\n"
                "python -m src.train --config configs\\baseline.yaml\n"
                "```"
            )
            with st.expander("🐛 Error Details"):
                st.code(str(e))
else:
    # Landing page when no file uploaded
    st.markdown("---")
    col_intro1, col_intro2, col_intro3 = st.columns(3)
    
    with col_intro1:
        st.markdown("### 🎯 Destination Prediction")
        st.write("AI-powered classification to predict vessel destination ports with Top-K accuracy")
    
    with col_intro2:
        st.markdown("### ⏱️ ETA Estimation")
        st.write("Real-time regression model for accurate arrival time predictions")
    
    with col_intro3:
        st.markdown("### 🗺️ Route Visualization")
        st.write("Interactive map showing vessel trajectories and waypoints")
    
    st.markdown("---")
    st.info("👈 **Get Started:** Upload an AIS CSV file from the sidebar to see predictions!")
    
    with st.expander("📋 Sample Data Format"):
        st.write("Your CSV should contain these columns:")
        st.code("""
timestamp,lat,lon,sog,cog,rot,mmsi,port_label
2024-01-01 00:00:00,37.7749,-122.4194,12.5,180.0,0.0,123456789,San Francisco
2024-01-01 00:01:00,37.7750,-122.4195,12.6,181.0,0.5,123456789,San Francisco
...
        """)
    
    with st.expander("🚀 Quick Start"):
        st.markdown("""
        1. **Upload Data**: Use `demo_data/sample_ais.csv` or your own AIS data
        2. **View Route**: See the vessel's trajectory on the interactive map
        3. **Get Predictions**: AI models predict destination and ETA automatically
        4. **Analyze**: Review Top-3 predictions and confidence scores
        """)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666; padding: 2rem;'>"
    "🚢 Vessel ETA Prediction System | Powered by XGBoost & Streamlit | "
    "<a href='https://github.com' style='color: #1f77b4;'>GitHub</a>"
    "</div>",
    unsafe_allow_html=True
)
