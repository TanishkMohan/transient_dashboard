import requests
import re
import streamlit as st
import concurrent.futures

def fetch_single_circular(cid: str) -> str:
    """Helper function to fetch the raw text of a single circular."""
    raw_url = f"https://gcn.nasa.gov/circulars/{cid}.txt"
    try:
        # We request the raw .txt file directly from NASA's backend
        resp = requests.get(raw_url, timeout=10)
        if resp.status_code == 200:
            return f"\n\n--- BEGIN GCN {cid} ---\n{resp.text}\n--- END GCN {cid} ---\n"
    except Exception:
        pass # If one circular fails, quietly skip it so the pipeline survives
    return ""

@st.cache_data(show_spinner="Searching NASA GCN Archive...")
def fetch_gcns_by_target(target_name: str, max_circulars: int = 20) -> str:
    """
    Scrapes the NASA GCN archive HTML for circular IDs, 
    then downloads their raw text in parallel.
    """
    search_url = "https://gcn.nasa.gov/circulars"
    
    # We put quotes around the target name for an exact phrase search
    params = {"query": f'"{target_name}"'}
    
    try:
        # 1. Fetch the HTML search page
        response = requests.get(search_url, params=params, timeout=15)
        response.raise_for_status()
        
        # 2. Extract Circular IDs using Regex
        # We look for the exact URL pattern NASA uses to link to circulars
        found_ids = re.findall(r'/circulars/(\d+)', response.text)
        
        # Remove duplicates while preserving order
        unique_ids = list(dict.fromkeys(found_ids))
        
        if not unique_ids:
            return ""
            
        # Limit to the requested number from your Streamlit slider
        target_ids = unique_ids[:max_circulars]
        
        # Reverse to chronological order (oldest first is better for finding T0)
        target_ids.reverse()
        
        # 3. Fetch texts in parallel for blazing speed
        combined_text = ""
        
        # Max_workers=10 means it will download 10 circulars at the exact same time
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            # .map() automatically preserves the chronological order of the results
            results = executor.map(fetch_single_circular, target_ids)
            for res in results:
                combined_text += res
                
        return combined_text

    except Exception as e:
        raise ConnectionError(f"GCN Scraper failed: {e}")

# --- Test the script ---
if __name__ == "__main__":
    print("Testing High-Speed GCN fetcher for GRB 221009A...")
    result = fetch_gcns_by_target("GRB 221009A", max_circulars=5)
    print(f"Successfully downloaded {len(result)} characters of data.")
    print(result[:500] + "\n...[truncated]")