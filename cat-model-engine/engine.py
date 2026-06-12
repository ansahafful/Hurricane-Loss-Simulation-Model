import numpy as np
import pandas as pd
from typing import Dict, Any

def calculate_financial_loss(impacts_df: pd.DataFrame, exposure_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates Ground Up Loss (GUL) by combining Mean Damage Ratios (MDR) with TIV.
    """
    # Merge TIV from exposure
    merged_df = impacts_df.merge(exposure_df[['LocID', 'TIV_Total']], on='LocID', how='left')
    
    # Ground Up Loss = TIV * MDR
    merged_df['Ground_Up_Loss'] = merged_df['TIV_Total'] * merged_df['MDR']
    
    return merged_df

def calculate_metrics(loss_df: pd.DataFrame, num_years: int) -> Dict[str, Any]:
    """
    Calculates actuarial risk metrics: AAL, AEP, OEP, and PML thresholds.
    """
    
    metrics = {}
    
    # 1. Average Annual Loss (AAL)
    # Total loss across the entire simulation divided by number of simulation years
    total_simulation_loss = loss_df['Ground_Up_Loss'].sum()
    aal = total_simulation_loss / num_years
    metrics['AAL'] = aal
    
    # Aggregate Loss per Event
    # Sum of all ground up losses for each individual event
    event_losses = loss_df.groupby('EventID')['Ground_Up_Loss'].sum().reset_index()
    event_losses.rename(columns={'Ground_Up_Loss': 'Event_Total_Loss'}, inplace=True)
    
    # If there are years with no events, we implicitly have events with 0 loss.
    # However, for Exceedance Probability (EP) curves, we care about the distribution
    # of years.
    
    # Since we didn't explicitly model 'Year' for each event, we approximate by distributing
    # the events randomly across the 'num_years' or by treating 'Event_Total_Loss' as an
    # approximation of the empirical distribution over the 'num_years' timeframe.
    # In rigorous models, each event occurs in a specific year, allowing aggregation of 
    # AEP (Aggregate Exceedance Probability) across years.
    # Here, we will map events to random years to calculate AEP properly.
    
    np.random.seed(42)
    # Assign each event to a random simulation year (1 to num_years)
    event_losses['Sim_Year'] = np.random.randint(1, num_years + 1, size=len(event_losses))
    
    # OEP (Occurrence Exceedance Probability) Curve
    # The max loss in a given year.
    year_max_loss = event_losses.groupby('Sim_Year')['Event_Total_Loss'].max().reset_index()
    
    # AEP (Aggregate Exceedance Probability) Curve
    # The total loss in a given year.
    year_sum_loss = event_losses.groupby('Sim_Year')['Event_Total_Loss'].sum().reset_index()
    
    # For years with no events, loss is 0
    # Create a full index of all simulation years
    all_years = pd.DataFrame({'Sim_Year': np.arange(1, num_years + 1)})
    
    oep_full = all_years.merge(year_max_loss, on='Sim_Year', how='left').fillna(0)
    aep_full = all_years.merge(year_sum_loss, on='Sim_Year', how='left').fillna(0)
    
    # Sort losses descending to calculate Return Periods
    oep_sorted = np.sort(oep_full['Event_Total_Loss'].values)[::-1]
    aep_sorted = np.sort(aep_full['Event_Total_Loss'].values)[::-1]
    
    # Rank and Return Period
    ranks = np.arange(1, num_years + 1)
    return_periods = num_years / ranks
    
    metrics['OEP_Curve'] = pd.DataFrame({
        'Return_Period': return_periods,
        'Loss': oep_sorted
    })
    
    metrics['AEP_Curve'] = pd.DataFrame({
        'Return_Period': return_periods,
        'Loss': aep_sorted
    })
    
    # Extract PMLs (Probable Maximum Loss)
    # Using interpolation if exact return period is not an integer rank
    pml_return_periods = [10, 50, 100, 250, 500]
    pmls = {}
    
    for rp in pml_return_periods:
        # P(Exceedance) = 1 / rp
        # Find index in sorted array: index = (1 / rp) * num_years - 1
        idx = (1.0 / rp) * num_years - 1.0
        # Simple nearest neighbor or interpolation (we'll do interpolation)
        idx_floor = int(np.floor(idx))
        idx_ceil = int(np.ceil(idx))
        
        if idx_floor < 0: 
            val = oep_sorted[0]
        elif idx_ceil >= num_years:
            val = oep_sorted[-1]
        else:
            weight = idx - idx_floor
            val = oep_sorted[idx_floor] * (1 - weight) + oep_sorted[idx_ceil] * weight
            
        pmls[f"{rp}_Year_OEP"] = val
        
        # Do the same for AEP
        if idx_floor < 0: 
            val_aep = aep_sorted[0]
        elif idx_ceil >= num_years:
            val_aep = aep_sorted[-1]
        else:
            weight = idx - idx_floor
            val_aep = aep_sorted[idx_floor] * (1 - weight) + aep_sorted[idx_ceil] * weight
            
        pmls[f"{rp}_Year_AEP"] = val_aep
        
    metrics['PMLs'] = pmls
    
    return metrics

if __name__ == "__main__":
    from exposure import generate_exposure
    from hazard import generate_events, calculate_wind_field
    from vulnerability import apply_vulnerability
    import time
    
    print("Testing Engine Pipeline...")
    
    exposures = generate_exposure(100)
    events = generate_events(1000, 0.5)
    
    wind_fields = calculate_wind_field(events, exposures)
    impacts = apply_vulnerability(wind_fields, exposures)
    losses = calculate_financial_loss(impacts, exposures)
    
    metrics = calculate_metrics(losses, 1000)
    
    print(f"\\nAAL: ${metrics['AAL']:,.2f}")
    print(f"100-Year OEP: ${metrics['PMLs']['100_Year_OEP']:,.2f}")
    print(f"250-Year OEP: ${metrics['PMLs']['250_Year_OEP']:,.2f}")
