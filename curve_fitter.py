import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, OptimizeWarning
import warnings

# Suppress covariance warnings for cleaner output during testing
warnings.filterwarnings('ignore', category=OptimizeWarning) 

# --- 1. Define the Mathematical Models in Magnitude Space ---

def single_powerlaw(log_t, alpha, constant):
    """
    Standard power law F ~ t^-alpha, translated to magnitude space.
    """
    return 2.5 * alpha * log_t + constant

def broken_powerlaw(log_t, alpha1, alpha2, log_t_break, mag_break):
    """
    Broken power law, translated to magnitude space as piecewise linear.
    """
    return np.piecewise(
        log_t, 
        [log_t < log_t_break, log_t >= log_t_break],
        [lambda x: mag_break + 2.5 * alpha1 * (x - log_t_break),
         lambda x: mag_break + 2.5 * alpha2 * (x - log_t_break)]
    )

# --- 2. The Fitter Logic ---

def fit_lightcurve(df: pd.DataFrame):
    """
    Identifies the best filter, fits the power laws, and returns the parameters.
    """
    # Filter out upper limits for the fit
    df_fit = df[df['is_upper_limit'] == False].copy()
    
    if df_fit.empty:
        return {"error": "No valid data points to fit."}

    # Find the filter with the maximum number of data points
    best_filter = df_fit['filter'].value_counts().idxmax()
    df_best = df_fit[df_fit['filter'] == best_filter].sort_values('delta_t_days')
    
    x_data = np.log10(df_best['delta_t_days'].values)
    y_data = df_best['magnitude'].values
    y_err = df_best['error'].values
    
    # Replace zeros in errors with a small number to prevent division by zero in weights
    y_err = np.where(y_err == 0, 0.1, y_err)

    n_points = len(x_data)
    results = {
        "best_filter": best_filter,
        "n_points": n_points,
        "fit_type": "None",
        "params": {}
    }

    if n_points < 2:
        results["error"] = "Not enough points to fit even a single line."
        return results

    # --- Attempt Single Power Law ---
    try:
        popt_single, pcov_single = curve_fit(
            single_powerlaw, x_data, y_data, sigma=y_err, absolute_sigma=True
        )
        results["fit_type"] = "Single"
        results["params"] = {
            "alpha": popt_single[0],
            "constant": popt_single[1]
        }
    except Exception as e:
        print(f"Single PL fit failed: {e}")

    # --- Attempt Broken Power Law (Requires at least 4 points) ---
    if n_points >= 4:
        # Provide reasonable initial guesses to help the solver
        # Guess break time in the middle, mag at the middle, and alphas ~ 1.0
        p0_broken = [1.0, 1.5, np.median(x_data), np.median(y_data)]
        bounds_broken = (
            [-10, -10, np.min(x_data), np.min(y_data) - 5], # Lower bounds
            [10, 10, np.max(x_data), np.max(y_data) + 5]    # Upper bounds
        )
        
        try:
            popt_broken, pcov_broken = curve_fit(
                broken_powerlaw, x_data, y_data, p0=p0_broken, bounds=bounds_broken, sigma=y_err
            )
            
            # Simple check: If alpha1 and alpha2 are vastly different, it found a real break
            # If they are almost identical, a single PL is better.
            if abs(popt_broken[0] - popt_broken[1]) > 0.1:
                results["fit_type"] = "Broken"
                results["params"] = {
                    "alpha_1": popt_broken[0],
                    "alpha_2": popt_broken[1],
                    "t_break_days": 10**popt_broken[2], # Convert back from log
                    "mag_break": popt_broken[3]
                }
        except Exception as e:
            # Silently fail back to Single PL if the solver can't find a break
            pass 

    return results

# --- Example Usage ---
if __name__ == "__main__":
    # Simulating data that clearly has a break at ~1 day
    t_days = np.array([0.1, 0.5, 0.8, 1.2, 2.0, 5.0])
    # Alpha 1 ~ 0.8, Alpha 2 ~ 1.5
    mags = np.array([17.0, 18.4, 18.9, 19.5, 20.3, 21.3]) 
    errs = np.array([0.1, 0.1, 0.1, 0.15, 0.2, 0.2])
    
    mock_data = pd.DataFrame({
        'delta_t_days': t_days,
        'filter': ['R'] * 6,
        'magnitude': mags,
        'error': errs,
        'is_upper_limit': [False] * 6
    })
    
    fit_results = fit_lightcurve(mock_data)
    print("Fit Results:")
    for key, value in fit_results.items():
        print(f"{key}: {value}")