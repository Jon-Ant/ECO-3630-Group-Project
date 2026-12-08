# ECO-3630-Group-Project

## Research Question
How do daily return linkages between major global commodities (Gold, WTI Crude Oil, Copper) and key currencies (AUD, CAD, ZAR, JPY, EUR) behave during extreme systemic financial stress relative to normal market conditions?

## Data Sources
* **Market Prices (2007–2025):** Downloaded via `yfinance` (`CL=F`, `HG=F`, `GC=F`, `DX-Y.NYB`, `AUDUSD=X`, `EURUSD=X`, `USDCAD=X`, `USDZAR=X`, `USDJPY=X`).

* **OFR Financial Stress Index (FSI):** Download the daily CSV manually from [financialresearch.gov](https://www.financialresearch.gov/financial-stress-index/) and save it as `data/raw/FSI_raw.csv` before running the pipeline.

## Setup & Execution Order
Install dependencies:
```bash
pip install -r requirements.txt
