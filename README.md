# Aqua Intelligence

### Predict. Monitor. Preserve.

AI-Powered Groundwater Intelligence Platform

## Project Title

Satellite-Based Modeling and Monitoring of
Groundwater Storage Using Machine Learning

## About the Project

Aqua Intelligence is a groundwater monitoring,
forecasting and environmental assessment platform
using satellite remote sensing, machine learning,
deep learning and computer vision.

## Key Features

- Satellite-based groundwater storage estimation
- 28 trained ML and DL forecasting models
- 1,108 geographical groundwater grid cells
- 4,432 regional forecast records
- 1, 3, 6 and 12-month forecasting horizons
- Interactive groundwater risk maps
- Explainable AI using SHAP
- Prediction uncertainty quantification
- Intelligent wrong-image detection using CLIP
- Automatic GPS metadata extraction
- Environmental RGB image analysis
- NDVI, NDWI, NDMI and NDBI analysis
- Automatic PDF and JSON report generation
- Interactive dashboard with selectable themes
- Local AI processing without LLMs or AI agents

## Technology Stack

Python, TensorFlow, Keras, PyTorch,
Scikit-learn, XGBoost, OpenCV, CLIP,
Streamlit, Plotly, Folium, Rasterio,
GeoPandas, Xarray, NumPy, Pandas,
SHAP and ReportLab.

## Data Sources

- NASA GRACE and GRACE-FO
- NASA GLDAS Noah
- CGWB groundwater monitoring datasets

## Model Performance

One-month ensemble test results:

- R2: 0.9798
- RMSE: 4.0718 cm
- MAE: 3.0535 cm

These metrics describe forecasting performance
against satellite-derived storage anomalies,
not direct groundwater measurement accuracy.

## Installation

Python 3.11 is recommended.

    python3.11 -m venv venv
    source venv/bin/activate
    python -m pip install -r requirements.txt

## Run the Application

    python -m streamlit run app/dashboard.py

Open http://localhost:8501

## Dataset and Model Availability

Large datasets, trained models and generated
forecast files are excluded from this repository.

They must be obtained separately and restored
to their original directory structure before
the application can run.

## Research Limitations

This project is a research prototype.
Forecasts use a fixed March 2026 origin.
Uploaded images provide environmental context,
not direct groundwater measurements.

Risk classifications are heuristic indicators.
Real multispectral validation and larger
independent image evaluation remain pending.

