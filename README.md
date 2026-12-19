# PlantOps AI — Industrial OEE Analytics & Predictive Maintenance

![PlantOps AI Cover](assets/plantops-cover.jpg)

End-to-end **Industry 4.0** analytics and predictive maintenance portfolio project for plastics manufacturing (injection molding, extrusion, thermoforming, and blow molding). Combines reproducible **SQL OEE / Scrap / Downtime Pareto** reporting with a leak-free **chronological Machine Learning pipeline (Scikit-Learn)** and holdout root-cause attribution.

---

## Business Problem

In high-volume plastic injection and extrusion plants, unplanned breakdowns and scrap spikes erode resin budgets and machine utilization weeks before they surface in monthly financial closes. Plant engineers and operations leaders need:

1. **Auditable, reproducible KPIs** (`OEE = Availability × Performance × Quality`, scrap rate, MTTR, and downtime Pareto) computed directly in SQL.
2. **Early predictive alerts** identifying high-risk operating batches before thermal drift, bearing vibration, or overdue preventive maintenance trigger scrap spikes or mechanical stops.
3. **Actionable root-cause attribution** translating model signals into concrete shop-floor maintenance actions and estimated financial ROI.

---

## Executed Pipeline Results (Out-of-Time Holdout)

- **Operational Scope:** 6,480 production batches across 6 machines (`INJ-01`, `INJ-02`, `EXT-01`, `EXT-02`, `TRM-01`, `SOP-01`), 3 production lines, 3 shifts, 180 days of telemetry.
- **SQL KPI Engine (`sql/oee_and_scrap_kpis.sql`):**
  - **Overall Plant OEE:** `80.4%` (`Availability 94.5%` × `Performance 87.9%` × `Quality 96.9%`)
  - **Overall Scrap Rate:** `3.14%` (`US$ 50,759` in 6-month raw-material scrap cost)
- **Chronological ML Benchmark (`65% Train / 15% Validation Threshold Calibration / 20% Future Test` — zero data leakage):**

| Model | ROC-AUC | PR-AUC | Recall | Precision | F1-Score | Calibrated Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.904 | 0.805 | 0.750 | 0.707 | 0.728 | 0.62 |
| Random Forest | 0.932 | 0.858 | 0.759 | 0.795 | 0.777 | 0.63 |
| **HistGradientBoosting (Selected)** | **0.928** | **0.864** | **0.741** | **0.812** | **0.775** | **0.72** |

- **Top Root-Cause Drivers (Holdout Permutation Importance):**
  1. **RMS Vibration (`vibration_mm_s`):** `42.9%`
  2. **Thermal Deviation (`temp_deviation_c`):** `25.0%`
  3. **Hours Since Preventive Maintenance (`hours_since_pm`):** `14.0%`
- **Conservative Annual Preventive ROI:** **`US$ 107,515 / year`** (assuming 35% mitigation of scrap and unplanned downtime costs on true-positive alerts at the calibrated operating threshold).

---

## Repository Structure

```text
plantops-ai/
├── assets/
│   └── plantops-cover.jpg          # Dark-mode architectural cover illustration
├── sql/
│   └── oee_and_scrap_kpis.sql      # ANSI / SQLite / PostgreSQL OEE, Scrap & MTTR queries
├── src/
│   ├── generate_plant_data.py      # Physics-inspired 6-month plant telemetry generator (SQLite + CSV)
│   └── run_pipeline.py             # SQL KPI engine + chronological ML benchmark + JSON export
├── outputs/
│   └── plantops_web_data.json      # Executed pipeline outputs powering the live web demo
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
git clone https://github.com/sjimenezch001/plantops-ai.git
cd plantops-ai

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
python src/generate_plant_data.py
python src/run_pipeline.py
```

Running both scripts reproduces the full SQLite database (`data/plantops.db`), SQL KPI aggregations, chronological model benchmark, permutation importance scores, and `outputs/plantops_web_data.json`.

---

## Live Interactive Demo

An interactive browser dashboard backed directly by `outputs/plantops_web_data.json` (featuring live Line/Shift OEE filters, downtime Pareto, ML model benchmarks, 7-day Machine Risk Radar, and Plant Analytics Q&A) is embedded in my portfolio at **[santiagoajimenez.vercel.app](https://santiagoajimenez.vercel.app/)**.

---

**Author:** Santiago A. Jiménez — Industrial Engineer & Data / BI Analyst • Joinville, Santa Catarina, Brazil  
**LinkedIn:** [linkedin.com/in/santiago-a-jimenez-a9b199227](https://www.linkedin.com/in/santiago-a-jimenez-a9b199227)
