# Industrial Predictive Maintenance Analysis

[![CI](https://github.com/oswa900/predictive-maintenance-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/oswa900/predictive-maintenance-analysis/actions/workflows/ci.yml)

Machine learning pipeline to predict unplanned industrial machine failures from sensor telemetry (**Industry 4.0 / Smart Manufacturing**).

## Business Problem

Unplanned equipment downtime in CNC and assembly lines causes significant OEE loss and emergency maintenance costs. By monitoring sensor telemetry (temperature, rotational speed, torque, and tool wear), maintenance teams can shift from **reactive** to **predictive** interventions.

## Dataset & Failure Modes

10,000 simulated industrial sensor records modeled after the **AI4I 2020 Predictive Maintenance** structure:
- **TWF:** Tool Wear Failure
- **HDF:** Heat Dissipation Failure
- **PWF:** Power Failure
- **OSF:** Overstrain Failure

## Methodology

1. **Feature Engineering (`src/train_model.py`):**
   - `temp_diff_k = process_temp_k - air_temp_k`
   - `power_w = torque_nm * angular_velocity`
   - `wear_torque_product = tool_wear_min * torque_nm`
2. **Imbalance Handling:** `RandomForestClassifier` with `class_weight="balanced"`.
3. **Diagnostics:** Classification report, ROC-AUC, confusion matrix, and feature importance charts saved to `reports/figures/`.

## How to Run

```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Generate sensor dataset
python src/generate_sensor_data.py

# 3. Train model & generate diagnostic plots
python src/train_model.py

# 4. Launch interactive simulator
python -m streamlit run app.py
```

## Testing

```bash
python -m unittest discover -s tests -v
```
