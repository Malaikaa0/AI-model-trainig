# Household Electricity Forecaster

Predicts how many units (kWh) a home will use the next day, using a random forest trained on real Lahore household data.

AI2002 Artificial Intelligence semester project, Path A (software). Team: Malaika (24i-3098) and Mohammad Ahmad (24i-3010), SE-A. Instructor: Dr. Bilal.

- **Live app:** https://ai-model-trainig-hxsfgwgqz9oszewjay4tqj.streamlit.app/
- **Source code:** https://github.com/Malaikaa0/AI-model-trainig

The app is deployed on Streamlit Community Cloud from this repository.

## Run the app on your computer

Needs Python 3.12. On Windows:

```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The trained model and the processed data are included, so no training is needed to run the app.

## Rebuild everything from the raw data

1. Download the PRECON archives and `metadata.csv` from [Open Data Pakistan](https://opendata.com.pk/dataset/precon-pakistan-residential-electricity-consumption-dataset).
2. Put `metadata.csv` in `data/raw/` and extract all house CSV files into `data/raw/houses/`.
3. Run:

```
python src/prepare_data.py      # clean, one row per house per day
python src/get_weather.py       # Lahore temperatures (needs internet)
python src/features.py          # model inputs
python src/explore.py           # exploration charts
python src/train.py             # train, compare, save the model
python src/analyse_results.py   # example and error analysis
python src/pipeline_diagram.py  # pipeline diagram for the report
python tests/test_project.py    # checks
```

## Folder layout

| Path | Contents |
| --- | --- |
| `app.py` | Streamlit application (its design is in `src/style.py`) |
| `src/` | Data preparation, features, training and analysis |
| `tests/` | Automated checks |
| `models/` | Saved model |
| `data/processed/`, `data/external/` | Cleaned daily data and temperatures |
| `report/` | Result tables and charts |

## Data

- PRECON: A. Nadeem and N. Arshad, "PRECON: Pakistan Residential Electricity Consumption Dataset", e-Energy 2019. [Project page](https://web.lums.edu.pk/~eig/precon.html)
- Weather: [Open-Meteo](https://open-meteo.com/) historical archive, CC BY 4.0

The raw PRECON files (about 1.2 GB) are not included.
