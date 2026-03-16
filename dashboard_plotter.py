import pandas as pd
import numpy as np
import plotly.graph_objects as go

def plot_interactive_lightcurve(df: pd.DataFrame, fit_results: dict):
    """
    Generates a rigorous, interactive log-linear lightcurve plot using Plotly.
    """
    fig = go.Figure()

    # Standard color mapping for common optical/NIR filters
    filter_colors = {
        'U': 'purple', 'B': 'blue', 'G': 'cyan', 'V': 'green',
        'R': 'red', 'I': 'orange', 'Z': 'darkred', 
        'Y': 'brown', 'J': 'olive', 'H': 'darkgreen', 'K': 'black',
        'X-RAY': 'magenta', 'WHITE': 'gray'
    }

    # 1. Plot the actual data points
    unique_filters = df['filter'].unique()
    
    for f in unique_filters:
        df_f = df[df['filter'] == f]
        
        # Split detections and upper limits
        detections = df_f[~df_f['is_upper_limit']]
        limits = df_f[df_f['is_upper_limit']]
        
        color = filter_colors.get(f, 'black') # Default to black if unknown filter

        # Plot Detections (Circles with Error Bars)
        if not detections.empty:
            fig.add_trace(go.Scatter(
                x=detections['delta_t_days'],
                y=detections['magnitude'],
                mode='markers',
                marker=dict(symbol='circle', color=color, size=8),
                error_y=dict(
                    type='data',
                    array=detections['error'],
                    visible=True,
                    color=color,
                    thickness=1.5
                ),
                name=f"{f} band",
                hovertemplate="<b>%{x:.3f} days</b><br>Mag: %{y:.2f} ± %{customdata:.2f}<extra></extra>",
                customdata=detections['error']
            ))
            
        # Plot Upper Limits (Downward Triangles, no error bars)
        if not limits.empty:
            fig.add_trace(go.Scatter(
                x=limits['delta_t_days'],
                y=limits['magnitude'],
                mode='markers',
                marker=dict(symbol='triangle-down', color=color, size=10, opacity=0.6),
                name=f"{f} band (Limit)",
                hovertemplate="<b>%{x:.3f} days</b><br>Mag: >%{y:.2f}<extra></extra>"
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
        title="<b>Transient Lightcurve</b>",
        xaxis=dict(
            title="Time after trigger (Days)",
            type="log", # This gives you the log-scale X axis
            gridcolor='lightgray',
            exponentformat='power'
        ),
        yaxis=dict(
            title="Apparent Magnitude",
            autorange="reversed", # CRITICAL: Brighter (lower numbers) at the top
            gridcolor='lightgray'
        ),
        plot_bgcolor='white',
        hovermode="closest",
        legend=dict(x=0.02, y=0.02, bgcolor='rgba(255,255,255,0.8)'),
        margin=dict(l=60, r=40, t=60, b=60)
    )

    # In a pure python script you would call fig.show(), 
    # but for Streamlit we will return the figure object.
    return fig