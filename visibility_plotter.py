from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation, AltAz, get_body
import astropy.units as u

def calculate_visibility_plot(ra_str: str, dec_str: str, 
                              target_date: datetime.date, 
                              lat: float, lon: float, elevation: float, 
                              utc_offset_hours: float):
    
    target = SkyCoord(ra_str, dec_str, unit=(u.deg, u.deg))
    observer_loc = EarthLocation(lat=lat*u.deg, lon=lon*u.deg, height=elevation*u.m)
    
    # RIGOROUS TIMEZONE MATH:
    # 1. Create a datetime at 00:00:00 local time for the requested date
    local_midnight = datetime.datetime.combine(target_date, datetime.time.min)
    # 2. Subtract the UTC offset to find what time that is in UTC
    utc_start = local_midnight - datetime.timedelta(hours=utc_offset_hours)
    # 3. Convert to Astropy Time object
    t_start = Time(utc_start)
        
    # Generate exactly 24 hours of data points (every 15 mins)
    time_grid = t_start + np.linspace(0, 24, 96) * u.hour
    
    altaz_frame = AltAz(obstime=time_grid, location=observer_loc)
    target_altaz = target.transform_to(altaz_frame)
    target_altitudes = target_altaz.alt.degree
    
    moon = get_body("moon", time_grid)
    moon_altitudes = moon.transform_to(altaz_frame).alt.degree
    moon_separation = target.separation(moon).degree
    
    # Convert back to local time exclusively for the X-axis labels
    local_times = time_grid.datetime + pd.Timedelta(hours=utc_offset_hours)

    fig = go.Figure()

    fig.add_trace(go.Scatter(x=local_times, y=target_altitudes, mode='lines', name='Target', line=dict(color='blue', width=3)))
    fig.add_trace(go.Scatter(x=local_times, y=moon_altitudes, mode='lines', name='Moon', line=dict(color='gray', width=2, dash='dash')))

    fig.update_layout(
        title=f"<b>Visibility on {target_date.strftime('%Y-%m-%d')} (Local Time)</b>",
        xaxis=dict(title="Local Time", tickformat="%H:%M", dtick=14400000), # Ticks every 4 hours
        yaxis=dict(title="Altitude (Deg)", range=[0, 90]),
        plot_bgcolor='white', hovermode="x unified",
        legend=dict(x=0.01, y=0.99, bgcolor='rgba(255,255,255,0.8)')
    )
    
    fig.add_hrect(y0=30, y1=90, fillcolor="green", opacity=0.1, layer="below", line_width=0)
    return fig

# --- Example Usage ---
if __name__ == "__main__":
    # Test coordinates (e.g., Crab Nebula)
    test_ra = "05h34m31.94s"
    test_dec = "+22d00m52.2s"
    
    visibility_fig = calculate_visibility_plot(test_ra, test_dec)
    print("Visibility plot generated. In a Streamlit app, use st.plotly_chart(visibility_fig).")