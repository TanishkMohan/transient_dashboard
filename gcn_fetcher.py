import requests
import streamlit as st

@st.cache_data(show_spinner="Searching NASA GCN Archive...")
def fetch_gcns_by_target(target_name: str, max_circulars: int = 15) -> str:
    """
    Programmatically searches the NASA GCN archive for the target name.
    Downloads the text of the matching circulars and compiles them into a single string.
    """
    # The modern NASA GCN search endpoint
    search_url = "https://gcn.nasa.gov/circulars"
    
    # We ask the server to return the data as machine-readable JSON, not HTML
    headers = {"Accept": "application/json"}
    
    # We put quotes around the target name for an exact phrase search
    params = {
        "query": f'"{target_name}"', 
        "limit": max_circulars
    }
    
    try:
        response = requests.get(search_url, headers=headers, params=params, timeout=15)
        response.raise_for_status() # Check for web errors (404, 500, etc.)
        
        data = response.json()
        items = data.get("items", [])
        
        if not items:
            return "" # Nothing found
            
        combined_text = ""
        
        # We stitch the circulars together chronologically (oldest first usually better for T0)
        # The API usually returns newest first, so we reverse the list
        for item in reversed(items):
            circ_id = item.get("circularId", "Unknown")
            subject = item.get("subject", "No Subject")
            body = item.get("body", "")
            
            # Format it clearly so the LLM knows where one circular ends and another begins
            combined_text += f"\n\n--- BEGIN GCN {circ_id} ---\nSUBJECT: {subject}\n{body}\n--- END GCN {circ_id} ---\n"
            
        return combined_text
        
    except Exception as e:
        raise ConnectionError(f"Failed to communicate with NASA GCN Archive: {e}")

# --- Test the script ---
if __name__ == "__main__":
    # If you run this file directly, it will test the connection
    print("Testing GCN fetcher for GRB 221009A...")
    result = fetch_gcns_by_target("GRB 221009A", max_circulars=3)
    print(f"Found {len(result)} characters of data.")
    print(result[:500] + "\n...[truncated]")