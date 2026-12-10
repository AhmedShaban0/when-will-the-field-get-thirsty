# When Will the Field Get Thirsty?

Satellite-based crop classification and next-pass water stress (ΔNDMI) forecasting in Egypt using Sentinel-2 L2A, FAO WaPOR, and classical tabular ML.

The pipeline has two stages: Stage 1 classifies the crop of each field from its seasonal Sentinel-2 NDVI curve, and Stage 2 forecasts next-pass soil moisture change (ΔNDMI) for water stress early warning. Results are served through a Streamlit app.

## Folder Structure

```
when-will-the-field-get-thirsty/
├── data/
│   ├── raw/          # Raw downloads: WaPOR labels, Sentinel-2 scenes, weather
│   ├── interim/      # Extracted per-field time series
│   └── processed/    # Final feature tables and forecast pairs
├── notebooks/        # Exploration and analysis notebooks
├── src/              # Pipeline source code
├── models/           # Trained model artifacts
├── outputs/
│   ├── figures/      # Plots and charts
│   └── tables/       # Result tables
└── docs/
    └── slides/       # Presentation material
```

## Quick Setup

Requires Python 3.14.

```bash
pip install -r requirements.txt
streamlit run app.py
```
