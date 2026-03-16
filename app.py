import streamlit as st
import pandas as pd
import json
from gcn_fetcher import fetch_gcns_by_target
from astropy.coordinates import SkyCoord
import astropy.units as u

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

# --- Universal Coordinate Parser ---
def parse_universal_coords(ra_str, dec_str):
    """Attempts to parse almost any RA/Dec format into decimal degrees."""
    try:
        # Try standard format: RA in hours (HH:MM:SS), Dec in degrees (DD:MM:SS)
        coord = SkyCoord(ra_str, dec_str, unit=(u.hourangle, u.deg))
    except ValueError:
        try:
            # Fallback: Assume the user typed raw decimal degrees for both
            coord = SkyCoord(ra_str, dec_str, unit=(u.deg, u.deg))
        except ValueError:
            st.error("❌ Coordinate format not recognized. Try 'HH:MM:SS' or decimal degrees.")
            st.stop()
    return str(coord.ra.degree), str(coord.dec.degree)

# --- 3. Sidebar: Mission Parameters ---
st.sidebar.title("Target Parameters")
target_name = st.sidebar.text_input("Target Name", value="GRB 221009A")
max_gcn_fetch = st.sidebar.slider("Max Circulars to Parse", min_value=5, max_value=250, value=20, step=5)

st.sidebar.markdown("---")
st.sidebar.markdown("### Coordinates")
# Added help tooltips and cleaner labels
ra_input = st.sidebar.text_input("RA", value="19h 13m 03.48s", help="Accepts HH:MM:SS, HHhMMmSSs, or Decimal Degrees")
dec_input = st.sidebar.text_input("Dec", value="+19d 46m 24.6s", help="Accepts DD:MM:SS, DDdMMmSSs, or Decimal Degrees")
t0_input = st.sidebar.text_input("Trigger Time (T0, UTC)", value="2022-10-09T13:16:59.000")

# Run the inputs through our universal parser immediately
ra_decimal_str, dec_decimal_str = parse_universal_coords(ra_input, dec_input)

st.sidebar.markdown("---")
st.sidebar.title("Observer Location")
lat_input = st.sidebar.number_input("Latitude (Decimal Degrees)", value=32.75, format="%.4f")
lon_input = st.sidebar.number_input("Longitude (Decimal Degrees)", value=79.3, format="%.4f")
elev_input = st.sidebar.number_input("Elevation (Meters)", value=4500.0)
utc_offset = st.sidebar.number_input("UTC Offset (Hours)", value=5.5)

obs_date = st.sidebar.date_input("Observation Date", "today")

st.sidebar.markdown("---")
st.sidebar.title("Expected Magnitude Predictor")
future_time_days = st.sidebar.slider("Predict Mag at T+ (Days)", 0.1, 30.0, 1.0)
# Defaulting to Mumbai coordinates for the lab baseline
lat_input = st.sidebar.number_input("Latitude (deg)", value=32.75, format="%.4f")
lon_input = st.sidebar.number_input("Longitude (deg)", value=79.3, format="%.4f")
elev_input = st.sidebar.number_input("Elevation (m)", value=4500.0)
utc_offset = st.sidebar.number_input("UTC Offset (hours)", value=5.5)

# --- 4. Main Interface ---
st.title(f"☄️ Transient Analysis Dashboard: {target_name}")

if st.button("Initialize Automated Pipeline", type="primary"):
    if not target_name.strip():
        st.error("Please enter a Target Name in the sidebar (e.g., GRB 221009A).")
        st.stop()
        
    # --- 5. Execution & Error Handling Pipeline ---
    
    # 5A. Auto-Fetch GCNs
    with st.spinner(f"📡 Pinging NASA GCN Archive for {target_name}..."):
        try:
            raw_gcn_text = fetch_gcns_by_target(target_name)
            if not raw_gcn_text:
                st.error(f"No circulars found for '{target_name}'. Check spelling or formatting.")
                st.stop()
            st.success("GCNs acquired successfully.")
        except Exception as e:
            st.error(str(e))
            st.stop()
            
# 5B. LLM Parsing
    with st.spinner("🧠 Gemini LLM extracting observation tables and physics parameters..."):
        try:
            extracted_json_str = cached_llm_parse(raw_gcn_text)
            extracted_data = json.loads(extracted_json_str)
            z_val = extracted_data.get("redshift")
            ep_val = extracted_data.get("ep_obs_kev")
            fluence_val = extracted_data.get("fluence_erg_cm2")
            
            # Grab the raw list of observations
            raw_obs_list = extracted_data.get("observations", [])
            
        except Exception as e:
            st.error(f"LLM Parsing Failed. The GCN text might be too complex or token limit reached. Error: {e}")
            st.stop()

    # --- NEW: The Data Verification Table ---
    st.markdown("---")
    st.subheader("🕵️ Data Verification Table")
    st.info("Cross-check the extracted values. If a magnitude or time looks wrong, check the GCN Number to find the source text.")
    
    if raw_obs_list:
        # Convert the raw JSON list directly into a Pandas DataFrame
        df_raw = pd.DataFrame(raw_obs_list)
        
        # Reorder columns so the most critical tracking info is on the left
        expected_cols = ['gcn_number', 'time_string', 'time_format', 'filter_band', 'magnitude', 'error', 'is_upper_limit']
        # Only select columns that actually exist to prevent crashes
        display_cols = [c for c in expected_cols if c in df_raw.columns]
        df_raw = df_raw[display_cols]
        
        # Display as a clean, interactive Streamlit dataframe
        st.dataframe(df_raw, use_container_width=True, hide_index=True)
    else:
        st.warning("No optical, IR, or X-ray observations were extracted from this batch of GCNs.")

    st.markdown("---")
    
    # Layout: Top Row for Stats and Image
    col1, col2, col3 = st.columns([1, 1, 1])
    # ... (The rest of your code continues normally from here)

    # Layout: Top Row for Stats and Image
    # ... (The rest of your app.py code starting from col1, col2, col3 = st.columns([1, 1, 1]) remains exactly the same!)
        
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
            image_url = cached_image_fetch(ra_decimal_str, dec_decimal_str)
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
            vis_fig = calculate_visibility_plot(
                ra_str=ra_decimal_str, 
                dec_str=dec_decimal_str, 
                target_date=obs_date, 
                lat=lat_input, 
                lon=lon_input, 
                elevation=elev_input, 
                utc_offset_hours=utc_offset
            )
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