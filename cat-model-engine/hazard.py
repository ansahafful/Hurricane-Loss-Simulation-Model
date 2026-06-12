import numpy as np
import pandas as pd
import geopandas as gpd

def generate_events(num_years: int = 100000, events_per_year_rate: float = 0.5) -> pd.DataFrame:
    """
    Generates a synthetic stochastic event set of hurricanes.
    
    Parameters
    ----------
    num_years : int
        Number of simulation years.
    events_per_year_rate : float
        Poisson rate of hurricane landfalls per year in the given bounding box.
        
    Returns
    -------
    pd.DataFrame
        DataFrame of synthetic hurricane events.
    """
    np.random.seed(42)
    
    # Determine number of events (Poisson distribution)
    total_events = np.random.poisson(lam=events_per_year_rate * num_years)
    
    # Landfall locations (Miami-Dade bounding box)
    lat_min, lat_max = 25.0, 27.0
    lon_min, lon_max = -81.0, -80.0
    
    lats = np.random.uniform(lat_min, lat_max, total_events)
    lons = np.random.uniform(lon_min, lon_max, total_events)
    
    # Central Pressure Deficit (delta P in hPa) - Weibull-like distribution for realistic extreme values
    # Minimum realistic is ~30 hPa, extremes can be ~100 hPa
    delta_p = np.random.weibull(a=1.5, size=total_events) * 30 + 20
    delta_p = np.clip(delta_p, 20, 120)
    
    # Radius of Maximum Winds (Rmax in nautical miles)
    # Negatively correlated with delta_p (intense storms often have smaller eyes)
    rmax = np.random.uniform(15, 45, total_events) - (delta_p / 120) * 10
    rmax = np.clip(rmax, 10, 50)
    
    # Maximum Sustained Wind Speed (Vmax in knots)
    # Using an empirical relationship: Vmax ≈ 13 * sqrt(delta_P)
    vmax = 13 * np.sqrt(delta_p)
    
    df = pd.DataFrame({
        'EventID': np.arange(1, total_events + 1),
        'Landfall_Lat': lats,
        'Landfall_Lon': lons,
        'Delta_P_hPa': delta_p,
        'Rmax_nm': rmax,
        'Vmax_knots': vmax
    })
    
    return df


def calculate_wind_field(events: pd.DataFrame, exposures: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Calculates the local wind speed at each exposure location for each event 
    using a simplified Holland Wind Profile model.
    
    Returns a DataFrame with columns [EventID, LocID, Local_Wind_Speed].
    """
    
    # Pre-extract numpy arrays for vectorization
    e_lat = events['Landfall_Lat'].values[:, np.newaxis] # Shape: (Num_Events, 1)
    e_lon = events['Landfall_Lon'].values[:, np.newaxis]
    vmax = events['Vmax_knots'].values[:, np.newaxis]
    rmax = events['Rmax_nm'].values[:, np.newaxis]
    
    x_lat = exposures['Latitude'].values # Shape: (Num_Exposures,)
    x_lon = exposures['Longitude'].values
    
    # Calculate Haversine distance (vectorized)
    # Earth radius in nautical miles ~ 3440
    R = 3440.0
    
    lat1 = np.radians(e_lat)
    lat2 = np.radians(x_lat)
    dlat = np.radians(x_lat - e_lat)
    dlon = np.radians(x_lon - e_lon)
    
    a = np.sin(dlat / 2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    dist_nm = R * c  # Shape: (Num_Events, Num_Exposures)
    
    # Holland wind profile (simplified Rankine-vortex-like decay)
    # For r <= Rmax: V = Vmax * (r / Rmax)
    # For r > Rmax: V = Vmax * (Rmax / r)^X (where X is a decay parameter, e.g., 0.5)
    
    # Avoid division by zero
    dist_nm = np.where(dist_nm == 0, 1e-6, dist_nm)
    
    local_wind = np.zeros_like(dist_nm)
    
    # Inside Rmax
    # Expand vmax and rmax to match dist_nm shape (Num_Events, Num_Exposures)
    vmax_expanded = np.broadcast_to(vmax, dist_nm.shape)
    rmax_expanded = np.broadcast_to(rmax, dist_nm.shape)
    
    mask_inside = dist_nm <= rmax_expanded
    local_wind[mask_inside] = vmax_expanded[mask_inside] * (dist_nm[mask_inside] / rmax_expanded[mask_inside])
    
    # Outside Rmax
    mask_outside = dist_nm > rmax_expanded
    # B parameter proxy for decay
    decay_param = 0.5
    local_wind[mask_outside] = vmax_expanded[mask_outside] * (rmax_expanded[mask_outside] / dist_nm[mask_outside])**decay_param
    
    # For a 100k year simulation with millions of event-location pairs, we want to return a 
    # melted dataframe, but filtering out very low wind speeds to save memory.
    threshold = 40.0 # Ignore wind speeds below 40 knots (negligible damage)
    
    event_idx, loc_idx = np.where(local_wind >= threshold)
    
    result_df = pd.DataFrame({
        'EventID': events['EventID'].values[event_idx],
        'LocID': exposures['LocID'].values[loc_idx],
        'Local_Wind_Speed': local_wind[event_idx, loc_idx]
    })
    
    return result_df

if __name__ == "__main__":
    from exposure import generate_exposure
    import time
    
    print("Generating exposures...")
    exposures = generate_exposure(1000)
    
    print("Generating events (10,000 year test)...")
    t0 = time.time()
    events = generate_events(num_years=10000, events_per_year_rate=0.5)
    print(f"Generated {len(events)} events in {time.time()-t0:.2f}s")
    
    print("Calculating wind fields...")
    t0 = time.time()
    wind_fields = calculate_wind_field(events, exposures)
    print(f"Calculated {len(wind_fields)} local wind impacts in {time.time()-t0:.2f}s")
    
    print(wind_fields.head())
