import os
import time
import argparse
import pandas as pd
import geopandas as gpd

from exposure import generate_exposure
from hazard import generate_events, calculate_wind_field
from vulnerability import apply_vulnerability
from engine import calculate_financial_loss, calculate_metrics
from visuals import plot_vulnerability_curves, plot_ep_curves, plot_exposure_heatmap

def run_pipeline(num_years: int = 100000, num_locations: int = 10000, output_dir: str = 'outputs'):
    """
    Executes the end-to-end catastrophe modeling simulation pipeline.
    """
    
    print("=" * 60)
    print(" HURRICANE CATASTROPHE LOSS SIMULATION MODEL ")
    print("=" * 60)
    print(f"Simulation Years : {num_years:,}")
    print(f"Exposure Points  : {num_locations:,}")
    print(f"Output Directory : {output_dir}")
    print("-" * 60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # ---------------------------------------------------------
    # 1. Exposure Generation
    # ---------------------------------------------------------
    print("\\n[1/6] Generating Exposure Portfolio...")
    t0 = time.time()
    exposures = generate_exposure(num_locations=num_locations)
    t_exp = time.time() - t0
    total_tiv = exposures['TIV_Total'].sum()
    print(f"      -> Created {len(exposures):,} properties. Total TIV: ${total_tiv:,.2f} (Time: {t_exp:.2f}s)")
    
    # ---------------------------------------------------------
    # 2. Hazard Generation (Stochastic Events)
    # ---------------------------------------------------------
    print("\\n[2/6] Generating Stochastic Event Set...")
    t0 = time.time()
    events = generate_events(num_years=num_years, events_per_year_rate=0.5)
    t_ev = time.time() - t0
    print(f"      -> Generated {len(events):,} hurricane landfalls (Time: {t_ev:.2f}s)")
    
    # ---------------------------------------------------------
    # 3. Wind Field Calculation
    # ---------------------------------------------------------
    print("\\n[3/6] Calculating Vectorized Wind Fields...")
    t0 = time.time()
    wind_fields = calculate_wind_field(events, exposures)
    t_wf = time.time() - t0
    print(f"      -> Calculated {len(wind_fields):,} localized wind impacts >= 40kts (Time: {t_wf:.2f}s)")
    
    # ---------------------------------------------------------
    # 4. Vulnerability Module
    # ---------------------------------------------------------
    print("\\n[4/6] Applying Engineering Damage Functions...")
    t0 = time.time()
    impacts = apply_vulnerability(wind_fields, exposures)
    t_vuln = time.time() - t0
    print(f"      -> Mapped Mean Damage Ratios (Time: {t_vuln:.2f}s)")
    
    # ---------------------------------------------------------
    # 5. Financial Engine Module
    # ---------------------------------------------------------
    print("\\n[5/6] Executing Monte Carlo Financial Engine...")
    t0 = time.time()
    losses = calculate_financial_loss(impacts, exposures)
    metrics = calculate_metrics(losses, num_years)
    t_fin = time.time() - t0
    print(f"      -> Extracted Actuarial Metrics (Time: {t_fin:.2f}s)")
    
    # ---------------------------------------------------------
    # 6. Output Generation
    # ---------------------------------------------------------
    print("\\n[6/6] Generating Executive Dashboards (Dark Mode)...")
    t0 = time.time()
    plot_vulnerability_curves(output_dir)
    plot_ep_curves(metrics, output_dir)
    plot_exposure_heatmap(exposures, events, output_dir)
    t_vis = time.time() - t0
    print(f"      -> Saved visual assets to '{output_dir}/' (Time: {t_vis:.2f}s)")
    
    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------
    total_time = t_exp + t_ev + t_wf + t_vuln + t_fin + t_vis
    
    print("\\n" + "=" * 60)
    print(" SIMULATION COMPLETE ")
    print("=" * 60)
    print(f"Total Execution Time : {total_time:.2f} seconds")
    print("-" * 60)
    print(" PORTFOLIO ACTUARIAL METRICS ")
    print("-" * 60)
    print(f"  Average Annual Loss (AAL) : ${metrics['AAL']:,.2f}")
    print(f"  100-Year Return Period PML: ${metrics['PMLs']['100_Year_OEP']:,.2f}")
    print(f"  250-Year Return Period PML: ${metrics['PMLs']['250_Year_OEP']:,.2f}")
    print(f"  500-Year Return Period PML: ${metrics['PMLs']['500_Year_OEP']:,.2f}")
    print("=" * 60 + "\\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Hurricane Catastrophe Model Pipeline.")
    parser.add_argument('--years', type=int, default=100000, help='Number of simulation years (default: 100,000)')
    parser.add_argument('--locations', type=int, default=10000, help='Number of synthetic properties (default: 10,000)')
    parser.add_argument('--outdir', type=str, default='outputs', help='Directory to save outputs (default: outputs)')
    
    args = parser.parse_args()
    
    run_pipeline(
        num_years=args.years,
        num_locations=args.locations,
        output_dir=args.outdir
    )
