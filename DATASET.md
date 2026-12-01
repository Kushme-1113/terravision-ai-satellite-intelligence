# Dataset Card — EuroSAT RGB Sentinel-2 Land Cover

## Source & License
- **Dataset:** EuroSAT RGB (`phelber/EuroSAT`, Zenodo `7711810`, Sentinel-2 Copernicus open data).
- **Volume:** `27,000` labeled `64×64` RGB satellite patches across `10` balanced land-cover classes (`2,000–3,000` per class): `AnnualCrop` (`3,000`), `Forest` (`3,000`), `HerbaceousVegetation` (`3,000`), `Residential` (`3,000`), `SeaLake` (`3,000`), `Highway` (`2,500`), `Industrial` (`2,500`), `PermanentCrop` (`2,500`), `River` (`2,500`), `Pasture` (`2,000`).

## Data Integrity Audit (`src/data_pipeline.py`)
- **Corrupt/Invalid Images:** `0`
- **Unexpected Dimensions or Non-RGB Modes:** `0`
- **Exact MD5 Duplicates:** `0`
- **Near-Duplicate dHash Collisions:** `294` patches detected across perceptual hashes.
- **Split Partition:** MD5-grouped stratified split (`train = 18,900`, `val = 4,050`, `test = 4,050`).

## Geographic Leakage & Redistribution Disclosures
- **Spatial Split Limitation:** EuroSAT RGB does not embed Sentinel-2 MGRS tile IDs or geographic coordinates, preventing regional spatial holdout validation. Nearby landscape patches may co-occur across splits.
- **Git Redistribution:** Full raw imagery (`data/raw/`) is excluded via `.gitignore`; `demo_data/samples/` retains 30 curated test patches (`3` per class) alongside the `15.6 MB` trained `EfficientNet-B0` checkpoint (`models/best_terravision.pt`) for reproducible Streamlit Cloud inference.
