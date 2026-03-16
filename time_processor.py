import pandas as pd
from astropy.time import Time
import astropy.units as u
import json

# --- IN time_processor.py ---

def normalize_lightcurve_data(t0_string: str, observations_json: str) -> pd.DataFrame:
    # ... [Keep your T0 parsing the same] ...
    
    clean_data = []
    for obs in obs_data:
        time_str = str(obs['time_string']).strip()
        fmt = str(obs['time_format']).lower()
        delta_t_days = None

        try:
            # 1. Handle Relative Times (Already T - T0)
            if 'day' in fmt:  # Catches 'days', 'days_from_trigger', etc.
                delta_t_days = float(re.sub(r'[^\d.]', '', time_str)) # Strips letters
            elif 'hour' in fmt or 'hr' in fmt:
                delta_t_days = float(re.sub(r'[^\d.]', '', time_str)) / 24.0
            elif 'second' in fmt or 'sec' in fmt:
                delta_t_days = float(re.sub(r'[^\d.]', '', time_str)) / 86400.0
            
            # 2. Handle Absolute Times
            elif 'mjd' in fmt:
                obs_time = Time(float(time_str), format='mjd', scale='utc')
                delta_t_days = (obs_time - t0).jd
            elif 'jd' in fmt and 'mjd' not in fmt:
                obs_time = Time(float(time_str), format='jd', scale='utc')
                delta_t_days = (obs_time - t0).jd
            elif 'utc' in fmt or 'iso' in fmt:
                # Replace space with T to force strict isot format if needed
                clean_time_str = time_str.replace(" ", "T")
                obs_time = Time(clean_time_str, format='isot', scale='utc')
                delta_t_days = (obs_time - t0).jd
            else:
                continue

            # Standardize Filter Names (Strip prime symbols for grouping, upper case)
            raw_filter = str(obs['filter_band']).upper().replace("'", "")
            
            clean_data.append({
                'gcn_number': obs.get('gcn_number', 'Unknown'),
                'delta_t_days': delta_t_days,
                'filter': raw_filter,
                'magnitude': float(obs['magnitude']),
                'error': float(obs['error']) if obs.get('error') else 0.0,
                'is_upper_limit': obs.get('is_upper_limit', False)
            })
            
        except Exception as e:
            print(f"Time parsing failed for {time_str} ({fmt}): {e}")
            continue

    df = pd.DataFrame(clean_data)
    if not df.empty:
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