# Catastrophe Risk Model Engine

## Overview
This directory contains a production-grade, stochastic **Hurricane Catastrophe Loss Simulation Engine**. Built entirely in Python, it mirrors the quantitative hazard, vulnerability, and financial modeling principles utilized by core industry catastrophe modeling firms (such as Verisk/AIR or Moody's RMS).

The engine runs a massive Monte Carlo simulation of synthetic hurricane landfalls across a geospatial grid of properties in South Florida (Miami-Dade), evaluating extreme risk profiles up to a 1,000-year return period.

---

## Mathematical & Architectural Modules

The simulation pipeline is broken down into four core vector-optimized modules:

### 1. Exposure Module (`exposure.py`)
Generates a highly-resolved synthetic property portfolio constrained to the Miami-Dade bounding box (Lat $25.0^\circ\text{N}$ to $27.0^\circ\text{N}$, Lon $-81.0^\circ\text{W}$ to $-80.0^\circ\text{W}$). 
* **Asset Allocation:** Total Insured Value (TIV) is modeled via a lognormal distribution ($\mu=13.0, \sigma=1.0$) and partitioned into Building (70%), Contents (20%), and Business Interruption (10%).
* **Classification:** Properties are spatially distributed and split by structural vulnerability parameters (**Wood Frame** vs. **Reinforced Concrete**).

### 2. Hazard Module (`hazard.py`)
Generates the Stochastic Event Set using a Poisson distribution for annual landfall frequency and a Weibull distribution for central pressure deficit ($\Delta P$).
* Evaluates local wind fields at every property coordinate using a parameterized **Holland Wind Profile**.
* Spatial distances are vectorized using a Haversine algorithm to avoid slow loop overhead. 
* To manage memory, local wind speeds below 40 knots are filtered out before materializing dataframes.

### 3. Vulnerability Module (`vulnerability.py`)
Applies engineering damage functions that map local wind speed (in knots) to a Mean Damage Ratio (MDR, ranging from 0.0 to 1.0).
* **Wood Frame:** Highly fragile; logistic curve centered at $\approx 90\text{ knots}$ ($50\%$ damage midpoint).
* **Reinforced Concrete:** Highly resilient; remains structurally sound ($\text{MDR} < 0.1$) until breached by intense hurricane-force winds ($\approx 120\text{--}140\text{ knots}$).

### 4. Financial Engine Module (`engine.py`)
Computes individual property Ground Up Losses ($\text{GUL} = \text{TIV} \times \text{MDR}$) and aggregates them across all active stochastic events to calculate macro actuarial risk metrics:
* **Average Annual Loss (AAL):** Expected long-term loss cost per year.
* **Occurrence Exceedance Probability (OEP):** Probability of the single largest event in a year exceeding a given loss threshold.
* **Aggregate Exceedance Probability (AEP):** Probability of the total accumulated annual losses exceeding a given threshold.
* **Probable Maximum Loss (PML):** Extrapolates exact pricing thresholds using linear rank interpolation for 10, 50, 100, 250, and 500-year return periods.

---

## Setup & Environment Verification

### Prerequisites
* Python 3.9 or higher
* `pip` package manager

### 1. Initialize the Virtual Environment
Always create and activate the virtual environment from the **root directory** of the repository to keep file paths stable:

```bash
# Ensure you are in the parent project directory
cd /path/to/Hurricane-Loss-Simulation-Model

# Create the virtual environment
python3 -m venv venv

# Activate the virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows (Command Prompt):
# venv\Scripts\activate.bat