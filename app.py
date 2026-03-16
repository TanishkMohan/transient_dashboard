import streamlit as st
import pandas as pd
import json

# Import our custom modules (ensure these files are in the same directory)
from gcn_parser import parse_gcn_circular
from time_processor import normalize_lightcurve_data
from curve_fitter import fit_lightcurve
from dashboard_plotter import plot_interactive_lightcurve
from visibility_plotter import calculate_visibility_plot
from reference_image import get_panstarrs_image_url
from amati_plotter import plot_amati_relation

# --- 1. Page Configuration ---
st.set_page_config(
    page_title="Transient Command Center",
    page_icon="🔭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Force Dark Mode via custom CSS injection for that military-grade look
st.markdown("""
    <style>
    .stApp { background-color: #0E1117; color: #FAFAFA; }
    .css-1d391kg { background-color: #262730; } /* Sidebar */
    h1, h2, h3 { color: #4DB6AC; } /* Teal accents for headers */
    </style>
""", unsafe_allow_html=True)

# --- 2. Caching Expensive Operations ---
# This prevents re-pinging APIs when you interact with the UI
@st.cache_data(show_spinner="Extracting data with Gemini LLM...")
def cached_llm_parse(gcn_text):
    return parse_gcn_circular(gcn_text)

@st.cache_data(show_spinner="Fetching Pan-STARRS Reference...")
def cached_image_fetch(ra, dec):
    return get_panstarrs_image_url(ra, dec)

# --- 3. Sidebar: Mission Parameters ---
st.sidebar.title("Target Parameters")
target_name = st.sidebar.text_input("Target Name", value="GRB 221009A")
ra_input = st.sidebar.text_input("RA (J2000)", value="19h 13m 03.48s")
dec_input = st.sidebar.text_input("Dec (J2000)", value="+19d 46m 24.6s")
t0_input = st.sidebar.text_input("Trigger Time (T0, UTC)", value="2022-10-09T13:16:59.000")

st.sidebar.markdown("---")
st.sidebar.title("Observer Location")
# Defaulting to Mumbai coordinates for the lab baseline
lat_input = st.sidebar.number_input("Latitude (deg)", value=19.1334, format="%.4f")
lon_input = st.sidebar.number_input("Longitude (deg)", value=72.9133, format="%.4f")
elev_input = st.sidebar.number_input("Elevation (m)", value=50.0)
utc_offset = st.sidebar.number_input("UTC Offset (hours)", value=5.5)

st.sidebar.markdown("---")
st.sidebar.title("Expected Magnitude Predictor")
future_time_days = st.sidebar.slider("Predict Mag at T+ (Days)", 0.1, 30.0, 1.0)

# --- 4. Main Interface ---
st.title(f"☄️ Transient Analysis Dashboard: {target_name}")

# Raw Data Input Area
st.subheader("Raw GCN Data Ingestion")
raw_gcn_text = st.text_area("Paste GCN Circular text here...", height=150)

if st.button("Initialize Analysis Pipeline", type="primary"):
    if not raw_gcn_text.strip():
        st.error("Please paste GCN text to begin analysis.")
        st.stop()
        
    # --- 5. Execution & Error Handling Pipeline ---
    
    # 5A. LLM Parsing
    try:
        extracted_json_str = cached_llm_parse(raw_gcn_text)
        # Parse the JSON to extract the high-energy parameters
        extracted_data = json.loads(extracted_json_str)
        z_val = extracted_data.get("redshift")
        ep_val = extracted_data.get("ep_obs_kev")
        fluence_val = extracted_data.get("fluence_erg_cm2")
    except Exception as e:
        st.error(f"LLM Parsing Failed. Check text format. Error: {e}")
        st.stop()

    # Layout: Top Row for Stats and Image
    col1, col2, col3 = st.columns([1, 1, 1])

    with col3:
        # 5B. Reference Image
        try:
            image_url = cached_image_fetch(ra_input, dec_input)
            if image_url:
                st.image(image_url, caption=f"Pan-STARRS (100px)", use_container_width=True)
            else:
                st.warning("No Pan-STARRS coverage.")
        except Exception as e:
            st.error("Image fetch failed.")

    # 5C. Time Processing & Mathematical Fitting
    try:
        # Ensure 'observations' key exists and convert back to string for the processor
        obs_json_str = json.dumps(extracted_data.get("observations", []))
        df = normalize_lightcurve_data(t0_input, obs_json_str)
        fit_results = fit_lightcurve(df)
        
        with col1:
            st.markdown("### 📊 Fit Statistics")
            st.write(f"**Best Filter:** {fit_results.get('best_filter', 'N/A')}")
            st.write(f"**Fit Type:** {fit_results.get('fit_type', 'Failed')}")
            if fit_results.get('fit_type') == 'Broken':
                t_b = fit_results['params']['t_break_days']
                st.write(f"**T_break:** {t_b:.3f} days")
                
        with col2:
            st.markdown("### 🔭 Predictions")
            if fit_results.get('fit_type') in ['Single', 'Broken']:
                # Calculate predicted mag based on slider
                # (You would insert the actual math call to your power law function here)
                st.info(f"Predicted Mag at T+{future_time_days}d: **(Math pending)**") 
            else:
                st.warning("Insufficient data for magnitude prediction.")
                
    except Exception as e:
        st.error(f"Lightcurve processing failed: {e}")

    # Layout: Middle Row for Lightcurve
    st.markdown("---")
    st.subheader("Optical / X-Ray Lightcurve")
    try:
        lc_fig = plot_interactive_lightcurve(df, fit_results)
        st.plotly_chart(lc_fig, use_container_width=True)
    except Exception as e:
        st.error(f"Lightcurve plotting failed: {e}")

    # Layout: Bottom Row for Visibility and Amati
    col4, col5 = st.columns(2)
    
    with col4:
        st.subheader("Target Visibility")
        try:
            vis_fig = calculate_visibility_plot(ra_input, dec_input, lat_input, lon_input, elev_input, utc_offset, t0_input)
            st.plotly_chart(vis_fig, use_container_width=True)
        except Exception as e:
            st.error(f"Visibility plotting failed: Check Coordinate formats. {e}")

    with col5:
        st.subheader("Amati Relation Diagnostics")
        try:
            amati_fig = plot_amati_relation(z=z_val, ep_obs=ep_val, fluence=fluence_val)
            st.plotly_chart(amati_fig, use_container_width=True)
        except Exception as e:
            st.error(f"Amati plotting failed: {e}")
            
    # Debug / Transparency Section
    with st.expander("View Raw LLM Extracted Data"):
        st.json(extracted_data)