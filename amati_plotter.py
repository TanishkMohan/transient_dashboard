import numpy as np
import pandas as pd
import plotly.graph_objects as go
from astropy.cosmology import FlatLambdaCDM
import astropy.units as u

# Set up standard cosmology (H0 = 70 km/s/Mpc, Om0 = 0.3)
cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

def calculate_amati_parameters(z: float, ep_obs: float, fluence: float):
    """
    Converts observed Ep and Fluence to rest-frame Ep,i and E_iso.
    Fluence should be in erg/cm^2. Ep_obs in keV.
    """
    # 1. Rest-frame peak energy
    ep_i = ep_obs * (1 + z)
    
    # 2. Luminosity Distance (convert to cm)
    dl_cm = cosmo.luminosity_distance(z).to(u.cm).value
    
    # 3. Isotropic Equivalent Energy (Assuming k-correction ~ 1 for rapid estimation)
    e_iso = (4 * np.pi * dl_cm**2 * fluence) / (1 + z)
    
    return ep_i, e_iso

def plot_amati_relation(z=None, ep_obs=None, fluence=None, background_csv_path=None):
    """
    Generates the Amati relation plot. Handles missing data gracefully.
    """
    fig = go.Figure()

    # --- 1. Load Background Data ---
    try:
        if background_csv_path:
            bg_data = pd.read_csv(background_csv_path)
            bg_e_iso = bg_data['E_iso'] # Assuming column names in your CSV
            bg_ep_i = bg_data['Ep_i']
        else:
            raise FileNotFoundError # Trigger the fallback
    except Exception:
        # Fallback dummy data representing the standard Long GRB track
        # E_iso ranges ~1e51 to ~1e54, Ep_i ranges ~50 to ~3000
        print("Warning: Background CSV not found. Using dummy standard track data.")
        bg_e_iso = np.logspace(51, 54, 50)
        # Amati relation roughly Ep_i \propto E_iso^0.5
        bg_ep_i = 100 * (bg_e_iso / 1e52)**0.5 * np.random.normal(1, 0.2, 50) 

    # Plot Background GRBs
    fig.add_trace(go.Scatter(
        x=bg_e_iso,
        y=bg_ep_i,
        mode='markers',
        marker=dict(color='lightgray', size=6, opacity=0.6),
        name='Historical GRBs',
        hoverinfo='skip'
    ))

    # --- 2. Calculate and Plot Target GRB ---
    if z is not None and ep_obs is not None and fluence is not None:
        try:
            target_ep_i, target_e_iso = calculate_amati_parameters(z, ep_obs, fluence)
            
            fig.add_trace(go.Scatter(
                x=[target_e_iso],
                y=[target_ep_i],
                mode='markers',
                marker=dict(symbol='star', color='red', size=18, line=dict(color='darkred', width=2)),
                name='<b>Current Target</b>',
                hovertemplate=(
                    "<b>Rest Frame Ep:</b> %{y:.1f} keV<br>"
                    "<b>E_iso:</b> %{x:.2e} erg<extra></extra>"
                )
            ))
        except Exception as e:
            print(f"Error calculating Amati parameters: {e}")
            _add_watermark(fig, "Math Error in Amati Calculation")
    else:
        # Graceful handling of missing parameters
        missing = []
        if z is None: missing.append("Redshift (z)")
        if ep_obs is None: missing.append("Ep")
        if fluence is None: missing.append("Fluence")
        _add_watermark(fig, f"Awaiting Data: {', '.join(missing)}")

    # --- 3. Format the Layout ---
    fig.update_layout(
        title="<b>Amati Relation (E<sub>p,i</sub> vs E<sub>iso</sub>)</b>",
        xaxis=dict(
            title="Isotropic Equivalent Energy, E<sub>iso</sub> (erg)",
            type="log",
            exponentformat='power',
            gridcolor='whitesmoke'
        ),
        yaxis=dict(
            title="Rest-frame Peak Energy, E<sub>p,i</sub> (keV)",
            type="log",
            gridcolor='whitesmoke'
        ),
        plot_bgcolor='white',
        legend=dict(x=0.02, y=0.98, bgcolor='rgba(255,255,255,0.8)'),
        margin=dict(l=60, r=40, t=60, b=60)
    )

    return fig

def _add_watermark(fig, text):
    """Adds a bold watermark to the plot when data is missing."""
    fig.add_annotation(
        x=0.5, y=0.5,
        xref="paper", yref="paper",
        text=text,
        showarrow=False,
        font=dict(size=20, color="rgba(200, 50, 50, 0.5)"),
        align="center"
    )

# --- Example Usage ---
if __name__ == "__main__":
    # Test with typical Long GRB parameters
    # z = 2.0, Ep_obs = 150 keV, Fluence = 5e-6 erg/cm^2
    amati_fig = plot_amati_relation(z=2.0, ep_obs=150.0, fluence=5e-6)
    
    # Test with missing redshift
    # missing_z_fig = plot_amati_relation(z=None, ep_obs=150.0, fluence=5e-6)
    
    print("Amati plot generated.")