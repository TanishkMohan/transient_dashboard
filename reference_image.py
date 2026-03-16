import requests
from astropy.coordinates import SkyCoord
import astropy.units as u

def get_panstarrs_image_url(ra_str: str, dec_str: str, size_pixels: int = 100) -> str:
    """
    Takes RA and Dec, queries the Pan-STARRS API, and returns a direct URL 
    to a generated RGB color cutout JPEG.
    """
    # 1. Standardize Coordinates to Decimal Degrees
    try:
        # Handles "12h34m56s +12d34m56s" formats
        coord = SkyCoord(ra_str, dec_str, unit=(u.hourangle, u.deg))
    except ValueError:
        # Handles raw decimal degrees
        coord = SkyCoord(ra_str, dec_str, unit=(u.deg, u.deg))
        
    ra_deg = coord.ra.degree
    dec_deg = coord.dec.degree

    # 2. Query STScI for the specific image filenames at these coordinates
    metadata_url = "https://ps1images.stsci.edu/cgi-bin/ps1filenames.py"
    params = {
        "ra": ra_deg,
        "dec": dec_deg,
        "filters": "yig"  # We request y, i, and g bands to map to Red, Green, Blue
    }
    
    response = requests.get(metadata_url, params=params)
    
    if response.status_code != 200:
        return None

    # Parse the plain text response into a dictionary of {filter: filename}
    lines = response.text.strip().split('\n')
    if len(lines) < 2:
        return None  # No images found at this location (e.g., too far south for PS1)

    headers = lines[0].split()
    file_dict = {}
    for line in lines[1:]:
        row = line.split()
        # Ensure we have enough columns to map
        if len(row) == len(headers):
            row_data = dict(zip(headers, row))
            file_dict[row_data['filter']] = row_data['filename']

    # 3. Construct the RGB Cutout URL
    # If the exact y, i, g filters aren't all available, fallback to a single band grayscale
    base_cutout_url = "https://ps1images.stsci.edu/cgi-bin/fitscut.cgi"
    
    if 'y' in file_dict and 'i' in file_dict and 'g' in file_dict:
        # Build the Color (RGB) URL
        cutout_url = (f"{base_cutout_url}?ra={ra_deg}&dec={dec_deg}&size={size_pixels}"
                      f"&format=jpg&red={file_dict['y']}&green={file_dict['i']}&blue={file_dict['g']}"
                      "&autoscale=99.75") # Autoscale enhances contrast for dim galaxies
    else:
        # Fallback to single band (whichever is available first)
        available_filter = list(file_dict.values())[0]
        cutout_url = (f"{base_cutout_url}?ra={ra_deg}&dec={dec_deg}&size={size_pixels}"
                      f"&format=jpg&red={available_filter}&autoscale=99.75")
        
    return cutout_url

# --- Example Usage ---
if __name__ == "__main__":
    # Test coordinates (e.g., a random galaxy)
    test_ra = "10h00m00s"
    test_dec = "+02d00m00s"
    
    image_url = get_panstarrs_image_url(test_ra, test_dec, size_pixels=100)
    
    if image_url:
        print("Success! Here is the URL for the Streamlit dashboard:")
        print(image_url)
    else:
        print("No Pan-STARRS coverage for these coordinates.")