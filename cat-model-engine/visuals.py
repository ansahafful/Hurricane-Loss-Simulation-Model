import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os
from typing import Dict, Any

# Define the Cyberpunk/Executive Dark Mode aesthetic
STYLE_PARAMS = {
    'bg_color': '#0f172a',        # Deep slate/charcoal gray
    'text_color': '#f8fafc',      # Crisp white
    'grid_color': '#334155',      # Muted gray for grids
    'accent_1': '#38bdf8',        # Electric blue
    'accent_2': '#818cf8',        # Indigo
    'accent_3': '#fb7185',        # Rose/Red for high risk
    'font_family': 'sans-serif'
}

def set_dark_theme():
    """Applies the dark theme to matplotlib globally."""
    plt.rcParams.update({
        'figure.facecolor': STYLE_PARAMS['bg_color'],
        'axes.facecolor': STYLE_PARAMS['bg_color'],
        'axes.edgecolor': STYLE_PARAMS['grid_color'],
        'axes.labelcolor': STYLE_PARAMS['text_color'],
        'xtick.color': STYLE_PARAMS['text_color'],
        'ytick.color': STYLE_PARAMS['text_color'],
        'grid.color': STYLE_PARAMS['grid_color'],
        'text.color': STYLE_PARAMS['text_color'],
        'font.family': STYLE_PARAMS['font_family'],
        'axes.grid': True,
        'grid.alpha': 0.5,
        'savefig.facecolor': STYLE_PARAMS['bg_color'],
        'savefig.edgecolor': STYLE_PARAMS['bg_color'],
    })

def plot_vulnerability_curves(output_dir: str):
    """
    Plots and saves the vulnerability curves (MDR vs Wind Speed).
    """
    set_dark_theme()
    from vulnerability import calculate_damage
    
    wind_speeds = np.linspace(30, 200, 200)
    wood = np.array(['Wood Frame'] * 200)
    rc = np.array(['Reinforced Concrete'] * 200)
    
    mdr_wood = calculate_damage(wind_speeds, wood)
    mdr_rc = calculate_damage(wind_speeds, rc)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(wind_speeds, mdr_wood, color=STYLE_PARAMS['accent_3'], linewidth=3, label='Wood Frame')
    ax.plot(wind_speeds, mdr_rc, color=STYLE_PARAMS['accent_1'], linewidth=3, label='Reinforced Concrete')
    
    ax.set_title('Vulnerability Curves: Mean Damage Ratio vs. Wind Speed', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Local Wind Speed (knots)', fontsize=12)
    ax.set_ylabel('Mean Damage Ratio (MDR)', fontsize=12)
    ax.legend(facecolor=STYLE_PARAMS['bg_color'], edgecolor=STYLE_PARAMS['grid_color'], fontsize=11)
    
    # Restrict axes
    ax.set_xlim(30, 200)
    ax.set_ylim(-0.05, 1.05)
    
    plt.tight_layout()
    file_path = os.path.join(output_dir, 'vulnerability_curves.png')
    plt.savefig(file_path, dpi=300)
    plt.close()
    print(f"Saved {file_path}")

def plot_ep_curves(metrics: Dict[str, Any], output_dir: str):
    """
    Plots and saves the Exceedance Probability (EP) Curves.
    """
    set_dark_theme()
    
    oep_df = metrics['OEP_Curve']
    aep_df = metrics['AEP_Curve']
    
    # Filter to interesting return periods (e.g., up to 1000 years)
    max_rp = 1000.0
    oep_df = oep_df[oep_df['Return_Period'] <= max_rp]
    aep_df = aep_df[aep_df['Return_Period'] <= max_rp]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot losses in millions for readability
    ax.plot(oep_df['Return_Period'], oep_df['Loss'] / 1e6, color=STYLE_PARAMS['accent_1'], linewidth=2.5, label='Occurrence EP (OEP)')
    ax.plot(aep_df['Return_Period'], aep_df['Loss'] / 1e6, color=STYLE_PARAMS['accent_2'], linewidth=2.5, linestyle='--', label='Aggregate EP (AEP)')
    
    ax.set_xscale('log')
    
    ax.set_title('Exceedance Probability (EP) Curve', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Return Period (Years)', fontsize=12)
    ax.set_ylabel('Loss Magnitude (USD Millions)', fontsize=12)
    
    # Format x-axis for log scale readability
    from matplotlib.ticker import ScalarFormatter
    ax.xaxis.set_major_formatter(ScalarFormatter())
    
    ax.legend(facecolor=STYLE_PARAMS['bg_color'], edgecolor=STYLE_PARAMS['grid_color'], fontsize=11)
    
    plt.tight_layout()
    file_path = os.path.join(output_dir, 'ep_curves.png')
    plt.savefig(file_path, dpi=300)
    plt.close()
    print(f"Saved {file_path}")

def plot_exposure_heatmap(exposures: gpd.GeoDataFrame, events: pd.DataFrame, output_dir: str):
    """
    Plots the geospatial exposure map colored by TIV, with sample hurricane tracks.
    """
    set_dark_theme()
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Plot exposures colored by TIV (using a colormap suitable for dark theme, e.g., 'magma')
    # Convert TIV to millions for the colorbar
    scatter = ax.scatter(
        exposures['Longitude'], 
        exposures['Latitude'], 
        c=exposures['TIV_Total'] / 1e6, 
        cmap='magma', 
        s=15, 
        alpha=0.8,
        zorder=2
    )
    
    cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Total Insured Value (USD Millions)', color=STYLE_PARAMS['text_color'])
    cbar.ax.yaxis.set_tick_params(color=STYLE_PARAMS['text_color'])
    cbar.ax.tick_params(labelsize=10)
    
    # Plot a few sample hurricane tracks (landfall points)
    sample_events = events.nlargest(10, 'Vmax_knots') # Top 10 strongest storms
    
    ax.scatter(
        sample_events['Landfall_Lon'],
        sample_events['Landfall_Lat'],
        color=STYLE_PARAMS['accent_1'],
        marker='x',
        s=100,
        linewidths=2,
        label='Top 10 Landfalls',
        zorder=3
    )
    
    ax.set_title('Exposure Portfolio Heatmap & Extreme Landfalls\\nMiami-Dade Bounding Box', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    
    ax.legend(facecolor=STYLE_PARAMS['bg_color'], edgecolor=STYLE_PARAMS['grid_color'])
    
    # Ensure correct aspect ratio for maps (Mercator projection roughly)
    # Cosine of average latitude (~26 deg)
    ax.set_aspect(1 / np.cos(np.radians(26.0)))
    
    plt.tight_layout()
    file_path = os.path.join(output_dir, 'exposure_heatmap.png')
    plt.savefig(file_path, dpi=300)
    plt.close()
    print(f"Saved {file_path}")

if __name__ == "__main__":
    from exposure import generate_exposure
    from hazard import generate_events
    from engine import calculate_financial_loss, calculate_metrics
    from vulnerability import apply_vulnerability
    from hazard import calculate_wind_field
    
    print("Testing visual generation...")
    os.makedirs('outputs', exist_ok=True)
    
    # Test generation
    exp = generate_exposure(500)
    ev = generate_events(1000, 0.5)
    wf = calculate_wind_field(ev, exp)
    imp = apply_vulnerability(wf, exp)
    loss = calculate_financial_loss(imp, exp)
    met = calculate_metrics(loss, 1000)
    
    plot_vulnerability_curves('outputs')
    plot_ep_curves(met, 'outputs')
    plot_exposure_heatmap(exp, ev, 'outputs')
