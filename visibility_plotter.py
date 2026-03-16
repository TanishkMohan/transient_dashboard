import numpy as np
import pandas as pd
import plotly.graph_objects as go
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation, AltAz, get_body
import astropy.units as u

def calculate_visibility_plot(ra_str: str, dec_str: str, 
                              lat: float = 19.1334, 
                              lon: float = 72.9133, 
                              elevation: float = 50.0, 
                              utc_offset_hours: float = 5.5,
                              time_start: str = None):
    """
    Calculates target altitude and moon separation over a 24-hour period 
    and returns an interactive Plotly figure.
    """
    
    # 1. Define the Target and Observer Location
    try:
        # Handles formats like "12h34m56s" or decimal degrees
        target = SkyCoord(ra_str, dec_str, unit=(u.hourangle, u.deg))
    except ValueError:
        target = SkyCoord(ra_str, dec_str, unit=(u.deg, u.deg))
        
    observer_loc = EarthLocation(lat=lat*u.deg, lon=lon*u.deg, height=elevation*u.m)
    
    # 2. Define the Time Grid (Next 24 hours from start_time)
    if time_start is None:
        t_start = Time.now()
    else:
        t_start = Time(time_start)
        
    # Create an array of times every 15 minutes for 24 hours
    time_grid = t_start + np.linspace(0, 24, 100) * u.hour
    
    # 3. Calculate Target Altitude and Moon Data
    # Set up the Altitude/Azimuth coordinate frame for our specific location and times
    altaz_frame = AltAz(obstime=time_grid, location=observer_loc)
    
    # Transform target to AltAz
    target_altaz = target.transform_to(altaz_frame)
    target_altitudes = target_altaz.alt.degree
    
    # Get Moon position and transform to AltAz
    moon = get_body("moon", time_grid)
    moon_altaz = moon.transform_to(altaz_frame)
    moon_altitudes = moon_altaz.alt.degree
    
    # Calculate separation between target and moon
    moon_separation = target.separation(moon).degree
    
    # Convert time grid to local time for the plot X-axis
    local_times = time_grid.datetime + pd.Timedelta(hours=utc_offset_hours)

    # 4. Build the Interactive Plotly Figure
    fig = go.Figure()

    # Add Target Altitude Line
    fig.add_trace(go.Scatter(
        x=local_times, 
        y=target_altitudes,
        mode='lines',
        name='Target Altitude',
        line=dict(color='blue', width=3),
        hovertemplate="<b>Local Time:</b> %{x}<br><b>Target Alt:</b> %{y:.1f}°<extra></extra>"
    ))

    # Add Moon Altitude Line (Dashed, gray)
    fig.add_trace(go.Scatter(
        x=local_times, 
        y=moon_altitudes,
        mode='lines',
        name='Moon Altitude',
        line=dict(color='gray', width=2, dash='dash'),
        hovertemplate="<b>Local Time:</b> %{x}<br><b>Moon Alt:</b> %{y:.1f}°<extra></extra>"
    ))

    # Add Moon Separation as text on hover for the target line
    # We overlay a transparent scatter just to hold the separation data cleanly
    fig.add_trace(go.Scatter(
        x=local_times,
        y=target_altitudes,
        mode='markers',
        marker=dict(color='rgba(0,0,0,0)'), # Invisible markers
        showlegend=False,
        customdata=moon_separation,
        hovertemplate="<b>Moon Separation:</b> %{customdata:.1f}°<extra></extra>"
    ))

    # 5. Format the Layout
    fig.update_layout(
        title=f"<b>Visibility Plot (Lat: {lat}°, Lon: {lon}°)</b>",
        xaxis=dict(
            title="Local Time",
            gridcolor='lightgray',
            tickformat="%H:%M\n%b %d" # Format as HH:MM and Month Day
        ),
        yaxis=dict(
            title="Altitude (Degrees)",
            range=[0, 90], # Limit y-axis from horizon to zenith
            gridcolor='lightgray'
        ),
        plot_bgcolor='white',
        hovermode="x unified", # Shows all data for a specific time simultaneously
        legend=dict(x=0.02, y=0.98, bgcolor='rgba(255,255,255,0.8)'),
        margin=dict(l=60, r=40, t=60, b=60)
    )

    # Add a green shaded region for optimal viewing (e.g., Altitude > 30 degrees)
    fig.add_hrect(
        y0=30, y1=90, 
        fillcolor="green", opacity=0.1, 
        layer="below", line_width=0,
    )

    return fig

# --- Example Usage ---
if __name__ == "__main__":
    # Test coordinates (e.g., Crab Nebula)
    test_ra = "05h34m31.94s"
    test_dec = "+22d00m52.2s"
    
    visibility_fig = calculate_visibility_plot(test_ra, test_dec)
    print("Visibility plot generated. In a Streamlit app, use st.plotly_chart(visibility_fig).")