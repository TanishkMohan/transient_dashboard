import pandas as pd
from astropy.time import Time
import astropy.units as u
import json
import re

def normalize_lightcurve_data(t0_string: str, observations_json: str) -> pd.DataFrame:
    """
    Takes the JSON output from the Gemini LLM, parses the times using Astropy,
    and returns a clean Pandas DataFrame with a unified T-T0 (days) column.
    """
    # 1. Parse the T0 trigger time
    try:
        if 'T' in t0_string or '-' in t0_string:
            t0 = Time(t0_string, format='isot', scale='utc')
        else:
            # Fallback if T0 is given as MJD
            t0 = Time(float(t0_string), format='mjd', scale='utc')
    except Exception as e:
        raise ValueError(f"Could not parse T0 string '{t0_string}': {e}")

    # 2. Load the JSON data from the LLM
    # THIS is the line that was missing and causing the crash!
    obs_data = json.loads(observations_json)
    
    clean_data = []

    # 3. Process each observation
    for obs in obs_data:
        time_str = str(obs['time_string']).strip()
        fmt = str(obs['time_format']).lower()
        delta_t_days = None

        try:
            # Handle relative times (already given as T-T0)
            if 'day' in fmt:
                delta_t_days = float(re.sub(r'[^\d.]', '', time_str))
            elif 'hour' in fmt or 'hr' in fmt:
                delta_t_days = float(re.sub(r'[^\d.]', '', time_str)) / 24.0
            elif 'second' in fmt or 'sec' in fmt:
                delta_t_days = float(re.sub(r'[^\d.]', '', time_str)) / 86400.0
            
            # Handle absolute times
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
                print(f"Warning: Unknown time format '{fmt}'. Skipping.")
                continue
                
            # Standardize Filter Names (Strip prime symbols for grouping, upper case)
            raw_filter = str(obs['filter_band']).upper().replace("'", "")
            
            # Append cleaned row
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

    # 4. Convert to a Pandas DataFrame
    df = pd.DataFrame(clean_data)
    
    # Sort chronologically
    if not df.empty:
        df = df.sort_values(by='delta_t_days').reset_index(drop=True)
    
    return df