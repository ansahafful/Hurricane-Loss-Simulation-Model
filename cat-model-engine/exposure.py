import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

def generate_exposure(num_locations: int = 1000) -> gpd.GeoDataFrame:
    """
    Generates a synthetic portfolio of properties within the Miami-Dade bounding box.
    
    Bounding Box (approximate):
    Lat 25.0N to 27.0N
    Lon -81.0W to -80.0W
    
    Parameters
    ----------
    num_locations : int
        Number of synthetic properties to generate.
        
    Returns
    -------
    gpd.GeoDataFrame
        GeoDataFrame containing property locations, TIV, and construction types.
    """
    # Seed for reproducibility
    np.random.seed(42)
    
    # Miami-Dade Bounding Box
    lat_min, lat_max = 25.0, 27.0
    lon_min, lon_max = -81.0, -80.0
    
    # Generate random coordinates
    lats = np.random.uniform(lat_min, lat_max, num_locations)
    lons = np.random.uniform(lon_min, lon_max, num_locations)
    
    # Construction types
    const_types = np.random.choice(
        ['Wood Frame', 'Reinforced Concrete'], 
        size=num_locations, 
        p=[0.7, 0.3]  # 70% Wood Frame, 30% RC
    )
    
    # TIV generation (lognormal distribution to mimic skewed property values)
    # Mean value roughly ~ 500k
    tiv_total = np.random.lognormal(mean=13.0, sigma=1.0, size=num_locations)
    
    # Split TIV into components: Building (70%), Contents (20%), BI (10%)
    tiv_building = tiv_total * 0.70
    tiv_contents = tiv_total * 0.20
    tiv_bi = tiv_total * 0.10
    
    # Create DataFrame
    df = pd.DataFrame({
        'LocID': np.arange(1, num_locations + 1),
        'Latitude': lats,
        'Longitude': lons,
        'Construction': const_types,
        'TIV_Building': tiv_building,
        'TIV_Contents': tiv_contents,
        'TIV_BI': tiv_bi,
        'TIV_Total': tiv_total
    })
    
    # Convert to GeoDataFrame
    geometry = [Point(xy) for xy in zip(df['Longitude'], df['Latitude'])]
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
    
    return gdf

if __name__ == "__main__":
    exposure = generate_exposure(100)
    print(exposure.head())
    print(f"\\nTotal Portfolio TIV: ${exposure['TIV_Total'].sum():,.2f}")
