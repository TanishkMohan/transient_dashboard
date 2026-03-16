import os
import streamlit as st
import google.generativeai as genai
from pydantic import BaseModel, Field
from typing import List, Optional

# Set your API key as an environment variable, or paste it directly here for testing
# genai.configure(api_key="YOUR_API_KEY_HERE")
genai.configure(api_key=st.secrets["GEMINI_API_KEY"])

# 1. Define the rigorous data structure using Pydantic
class Observation(BaseModel):
    time_string: str = Field(description="The exact time string as written in the text (e.g., 'T+45s', '59867.234')")
    time_format: str = Field(description="The format of the time (e.g., 'MJD', 'JD', 'UTC', 'seconds_from_T0', 'hours_from_trigger')")
    filter_band: str = Field(description="The optical/IR filter used. Standardize r, R, r' to 'R'.")
    magnitude: float = Field(description="The measured magnitude or upper limit.")
    error: Optional[float] = Field(description="The error on the magnitude, if provided. Null if not provided or if upper limit.")
    is_upper_limit: bool = Field(description="True if this is an upper limit (e.g., indicated by '>', 'limit', or no error given in that context).")

class GCNData(BaseModel):
    t0_trigger: Optional[str] = Field(description="The trigger time (T0) of the burst.")
    redshift: Optional[float] = Field(description="The spectroscopic or photometric redshift (z), if reported.")
    ep_obs_kev: Optional[float] = Field(description="The observed peak energy (Ep) in keV, typically from Fermi GBM or Swift BAT.")
    fluence_erg_cm2: Optional[float] = Field(description="The burst fluence in erg/cm^2.")
    xray_flux_summary: Optional[str] = Field(description="A brief text summary of the X-ray flux reported (e.g., '1.2e-9 erg/cm2/s at T+11 hrs').")
    observations: List[Observation]

# 2. Initialize the model
# We use gemini-2.5-pro for complex reasoning and accurate text extraction
model = genai.GenerativeModel("gemini-2.5-flash")

def parse_gcn_circular(gcn_text: str) -> str:
    """
    Passes the GCN text to the LLM and forces it to return data matching the GCNData schema.
    """
    prompt = f"""
    You are an expert astrophysicist parsing a GCN circular. 
    Extract all photometric observations from the following text. 
    Be extremely rigorous. If a value is an upper limit, mark it accordingly.
    
    GCN Text:
    {gcn_text}
    """
    
    print("Sending to Gemini API for extraction...")
    
    # Force the model to output JSON that perfectly matches our Pydantic schema
    response = model.generate_content(
        prompt,
        generation_config=genai.GenerationConfig(
            response_mime_type="application/json",
            response_schema=GCNData,
            temperature=0.0 # Keep temperature at 0 for strict, deterministic extraction
        ),
    )
    
    return response.text

# --- Testing the script ---
if __name__ == "__main__":
    # A mock snippet of a messy GCN circular
    sample_gcn = """
    We observed the field of GRB 221009A (Swift trigger 1126853) with the 1.0m telescope.
    Observations started at 2022-10-09 14:15:00 UTC.
    We obtained the following magnitudes:
    T-T0 (hours) | Filter | Mag   | Error
    1.2          | r'     | 18.5  | 0.1
    1.5          | R      | 18.7  | 0.15
    2.0          | z      | > 20.1| 
    """
    
    extracted_json = parse_gcn_circular(sample_gcn)
    print("\nExtracted Structured Data:")
    print(extracted_json)