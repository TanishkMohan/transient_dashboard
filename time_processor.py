import pandas as pd
from astropy.time import Time
import astropy.units as u
import json

def normalize_lightcurve_data(t0_string: str, observations_json: str) -> pd.DataFrame:
    """
    Takes the JSON output from the Gemini LLM, parses the times using Astropy,
    and returns a clean Pandas DataFrame with a unified T-T0 (days) column.
    """
    # 1. Parse the T0 trigger time
    # Assuming T0 is provided in UTC ISO format (e.g., '2022-10-09T13:16:59.000')
    # If the LLM gives it in MJD, Astropy can handle that too.
    try:
        if 'T' in t0_string or '-' in t0_string:
            t0 = Time(t0_string, format='isot', scale='utc')
        else:
            # Fallback if T0 is given as MJD
            t0 = Time(float(t0_string), format='mjd', scale='utc')
    except Exception as e:
        raise ValueError(f"Could not parse T0 string '{t0_string}': {e}")

    # 2. Load the JSON data from the LLM
    # In a real pipeline, you'd pass the Pydantic objects directly, 
    # but here we simulate taking the JSON string from Step 1.
    obs_data = json.loads(observations_json)
    
    clean_data = []

    # 3. Process each observation
    for obs in obs_data:
        time_str = obs['time_string']
        fmt = obs['time_format'].lower()
        
        delta_t_days = None

        try:
            # Handle absolute times
            if fmt == 'mjd':
                obs_time = Time(float(time_str), format='mjd', scale='utc')
                delta_t_days = (obs_time - t0).jd
            elif fmt == 'jd':
                obs_time = Time(float(time_str), format='jd', scale='utc')
                delta_t_days = (obs_time - t0).jd
            elif fmt == 'utc' or fmt == 'isot':
                obs_time = Time(time_str, format='isot', scale='utc')
                delta_t_days = (obs_time - t0).jd
            
            # Handle relative times (already given as T-T0)
            elif 'second' in fmt or 'sec' in fmt:
                delta_t_days = float(time_str.replace('T+', '').replace('s', '')) / 86400.0
            elif 'hour' in fmt or 'hr' in fmt:
                delta_t_days = float(time_str.replace('T+', '').replace('h', '')) / 24.0
            elif 'day' in fmt:
                delta_t_days = float(time_str.replace('T+', '').replace('d', ''))
            else:
                print(f"Warning: Unknown time format '{fmt}'. Skipping.")
                continue
                
            # Append cleaned row
            clean_data.append({
                'delta_t_days': delta_t_days,
                'filter': obs['filter_band'].upper(), # Ensure standardization (e.g., R, X-RAY)
                'magnitude': float(obs['magnitude']),
                'error': float(obs['error']) if obs.get('error') else 0.0,
                'is_upper_limit': obs['is_upper_limit']
            })
            
        except Exception as e:
            print(f"Error parsing observation {time_str} with format {fmt}: {e}")
            continue

    # 4. Convert to a Pandas DataFrame for easy plotting and math
    df = pd.DataFrame(clean_data)
    
    # Sort chronologically
    df = df.sort_values(by='delta_t_days').reset_index(drop=True)
    
    return df

# --- Testing the script ---
if __name__ == "__main__":
    # Mock T0 from a Swift/SVOM trigger
    t0_mock = "2022-10-09T13:16:59.000"
    
    # Mock JSON output that we would have received from our LLM parser in Step 1
    llm_output = """
    [
        {"time_string": "1.2", "time_format": "hours", "filter_band": "R", "magnitude": 18.5, "error": 0.1, "is_upper_limit": false},
        {"time_string": "59861.65", "time_format": "mjd", "filter_band": "R", "magnitude": 18.7, "error": 0.15, "is_upper_limit": false},
        {"time_string": "T+7200s", "time_format": "seconds", "filter_band": "X-Ray", "magnitude": 20.1, "error": null, "is_upper_limit": true}
    ]
    """
    
    processed_df = normalize_lightcurve_data(t0_mock, llm_output)
    print("Standardized DataFrame (Ready for Plotly/SciPy):")
    print(processed_df)