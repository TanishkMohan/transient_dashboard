import pandas as pd
import numpy as np
import plotly.graph_objects as go

# --- IN dashboard_plotter.py ---
import plotly.graph_objects as go
import numpy as np

def plot_interactive_lightcurve(df: pd.DataFrame, fit_results: dict):
    fig = go.Figure()

    # Exhaustive dictionary for all optical, UV, and IR filters
    optical_colors = {
        'U': '#8A2BE2', 'B': '#0000FF', 'V': '#00FF00', 'R': '#FF0000', 'I': '#8B0000',
        'G': '#00CED1', 'Z': '#800000', 'Y': '#DAA520', 'J': '#B8860B', 'H': '#D2691E', 'K': '#A0522D',
        'WHITE': '#808080', 'CLEAR': '#A9A9A9', 'L': '#FF8C00',
        # Swift UVOT
        'UVW1': '#9370DB', 'UVM2': '#483D8B', 'UVW2': '#4B0082',
        # SVOM / VT
        'VT_B': '#1E90FF', 'VT_R': '#DC143C'
    }

    # Filter out X-Ray and Gamma explicitly
    df_optical = df[~df['filter'].str.contains('X|GAMMA|RADIO', na=False, case=False)]
    unique_filters = df_optical['filter'].unique()

    for f in unique_filters:
        df_f = df_optical[df_optical['filter'] == f]
        detections = df_f[~df_f['is_upper_limit']]
        limits = df_f[df_f['is_upper_limit']]
        
        # Assign color, default to black if weird filter
        color = optical_colors.get(f, '#000000') 

        if not detections.empty:
            fig.add_trace(go.Scatter(
                x=detections['delta_t_days'], y=detections['magnitude'],
                mode='markers',
                marker=dict(symbol='circle', color=color, size=9, line=dict(color='black', width=1)),
                error_y=dict(type='data', array=detections['error'], visible=True, color=color, thickness=1.5),
                name=f"{f} Band", # This explicitly creates the legend label
                showlegend=True,
                hovertemplate="<b>%{x:.4f} d</b><br>Mag: %{y:.2f} ± %{customdata:.2f}<br>GCN: %{text}<extra></extra>",
                customdata=detections['error'],
                text=detections['gcn_number']
            ))
            
        if not limits.empty:
            fig.add_trace(go.Scatter(
                x=limits['delta_t_days'], y=limits['magnitude'],
                mode='markers',
                marker=dict(symbol='triangle-down', color=color, size=11, opacity=0.7),
                name=f"{f} Limit",
                showlegend=True,
                hovertemplate="<b>%{x:.4f} d</b><br>Mag: >%{y:.2f}<br>GCN: %{text}<extra></extra>",
                text=limits['gcn_number']
            ))

    # 2. Plot the Fitted Power Law Line
    if fit_results.get("fit_type") in ["Single", "Broken"]:
        best_filter = fit_results["best_filter"]
        params = fit_results["params"]
        
        # Create a smooth line of X values (time in days) across the range of the plot
        x_min, x_max = df['delta_t_days'].min(), df['delta_t_days'].max()
        x_fit = np.logspace(np.log10(x_min), np.log10(x_max), 200)
        log_x_fit = np.log10(x_fit)
        
        if fit_results["fit_type"] == "Single":
            y_fit = 2.5 * params["alpha"] * log_x_fit + params["constant"]
            label = f"Single PL Fit ({best_filter})"
            
        elif fit_results["fit_type"] == "Broken":
            # Recreate the broken PL math for the plot
            y_fit = np.piecewise(
                log_x_fit,
                [log_x_fit < np.log10(params["t_break_days"]), log_x_fit >= np.log10(params["t_break_days"])],
                [lambda x: params["mag_break"] + 2.5 * params["alpha_1"] * (x - np.log10(params["t_break_days"])),
                 lambda x: params["mag_break"] + 2.5 * params["alpha_2"] * (x - np.log10(params["t_break_days"]))]
            )
            label = f"Broken PL Fit ({best_filter})<br>T_break: {params['t_break_days']:.3f} d"
            
            # Add a vertical dashed line to mark the exact break time
            fig.add_vline(x=params["t_break_days"], line_width=1.5, line_dash="dash", line_color="green", opacity=0.7)

        # Draw the fit line
        fig.add_trace(go.Scatter(
            x=x_fit,
            y=y_fit,
            mode='lines',
            line=dict(color='red', width=2, dash='dash'),
            name=label,
            hoverinfo='skip' # Don't clutter the hover box with line data
        ))

    # 3. Format the Layout (Log X, Reversed Linear Y)
    fig.update_layout(
            title=dict(text="<b>Optical / NIR / UV Lightcurve</b>", font=dict(color="black")),
            xaxis=dict(
                title="Time since trigger (Days)", type="log", 
                gridcolor='#E0E0E0', exponentformat='power', 
                color="black" # Forces axis line, ticks, and label to black
            ),
            yaxis=dict(
                title="Apparent Magnitude", autorange="reversed", 
                gridcolor='#E0E0E0', color="black"
            ),
            plot_bgcolor='white',
            paper_bgcolor='white', # Forces the space around the plot to be white
            hovermode="closest",
            legend=dict(
                x=0.99, y=0.99, xanchor='right', yanchor='top', 
                bgcolor='rgba(255,255,255,0.95)', bordercolor='black', borderwidth=1,
                font=dict(color="black") # Forces the legend text to black
            ),
            margin=dict(l=60, r=40, t=60, b=60)
        )
    return fig