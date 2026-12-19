"""Generate realistic 6-month plastics manufacturing telemetry and load into SQLite."""
from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

SEED = 42

MACHINES = [
    {
        "line_id": "Linha A — Injeção",
        "machine_id": "INJ-01",
        "machine_type": "Injetora 250T",
        "ideal_cycle_sec": 24.0,
        "nom_temp_c": 215.0,
        "nom_pressure_bar": 110.0,
        "base_vib": 2.1,
        "unit_cost_usd": 0.42,
        "wear_rate": 1.0,
    },
    {
        "line_id": "Linha A — Injeção",
        "machine_id": "INJ-02",
        "machine_type": "Injetora 350T",
        "ideal_cycle_sec": 28.0,
        "nom_temp_c": 222.0,
        "nom_pressure_bar": 128.0,
        "base_vib": 2.7,
        "unit_cost_usd": 0.56,
        "wear_rate": 1.35,
    },
    {
        "line_id": "Linha B — Extrusão",
        "machine_id": "EXT-01",
        "machine_type": "Extrusora Dupla Rosca",
        "ideal_cycle_sec": 18.0,
        "nom_temp_c": 198.0,
        "nom_pressure_bar": 95.0,
        "base_vib": 2.9,
        "unit_cost_usd": 0.48,
        "wear_rate": 1.45,
    },
    {
        "line_id": "Linha B — Extrusão",
        "machine_id": "EXT-02",
        "machine_type": "Extrusora de Perfil",
        "ideal_cycle_sec": 20.0,
        "nom_temp_c": 195.0,
        "nom_pressure_bar": 90.0,
        "base_vib": 2.0,
        "unit_cost_usd": 0.44,
        "wear_rate": 0.95,
    },
    {
        "line_id": "Linha C — Termo & Sopro",
        "machine_id": "TRM-01",
        "machine_type": "Termoformadora",
        "ideal_cycle_sec": 16.0,
        "nom_temp_c": 172.0,
        "nom_pressure_bar": 72.0,
        "base_vib": 1.8,
        "unit_cost_usd": 0.31,
        "wear_rate": 0.85,
    },
    {
        "line_id": "Linha C — Termo & Sopro",
        "machine_id": "SOP-01",
        "machine_type": "Sopradora Industrial",
        "ideal_cycle_sec": 22.0,
        "nom_temp_c": 205.0,
        "nom_pressure_bar": 102.0,
        "base_vib": 2.4,
        "unit_cost_usd": 0.39,
        "wear_rate": 1.15,
    },
]

SHIFTS = [
    ("Turno 1 (Manhã)", 0, 1.00),
    ("Turno 2 (Tarde)", 8, 1.05),
    ("Turno 3 (Noite)", 16, 1.22),
]


def generate_dataset(days: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    start_date = datetime(2026, 6, 1, 6, 0, 0)
    rows = []

    for m in MACHINES:
        hours_since_pm = float(rng.uniform(20, 180))
        for d in range(days):
            # Subtle ambient humidity wave (Santa Catarina subtropical humidity shifts)
            day_humidity = float(np.clip(58 + 14 * np.sin(2 * np.pi * d / 27.0) + rng.normal(0, 4.5), 35, 90))
            for shift_name, hour_offset, shift_factor in SHIFTS:
                # 2 four-hour production batches per 8h shift -> 180 * 3 * 2 * 6 = 6,480 batches
                for block in range(2):
                    ts = start_date + timedelta(days=d, hours=hour_offset + block * 4)
                    planned_min = 240.0

                    # Preventive maintenance reset periodically
                    if hours_since_pm >= rng.uniform(340, 460):
                        hours_since_pm = 0.0

                    wear_index = (hours_since_pm / 360.0) * m["wear_rate"]
                    temp_drift = float(rng.normal(0.5 * wear_index * shift_factor, 2.8 + 1.8 * wear_index))
                    barrel_temp = m["nom_temp_c"] + temp_drift
                    pressure_dev = float(rng.normal(0.0, 3.2 + 2.5 * wear_index))
                    pressure_bar = m["nom_pressure_bar"] + pressure_dev
                    vibration = float(
                        max(
                            0.8,
                            m["base_vib"]
                            + 1.65 * (wear_index ** 1.35)
                            + rng.normal(0, 0.35 + 0.15 * wear_index),
                        )
                    )
                    humidity = float(np.clip(day_humidity + rng.normal(0, 2.5), 32, 92))

                    # Underlying physical risk score with realistic nonlinear equipment interactions
                    thermal_stress = max(0.0, abs(temp_drift) - 3.5) / 4.2
                    pressure_stress = max(0.0, abs(pressure_dev) - 4.8) / 5.2
                    vib_stress = max(0.0, vibration - (m["base_vib"] + 1.15)) / 1.15
                    moisture_stress = max(0.0, humidity - 65.0) / 13.0
                    pm_stress = max(0.0, (hours_since_pm - 230.0) / 120.0)
                    interaction_stress = (vib_stress * pm_stress * 1.4) + (thermal_stress * moisture_stress * 1.2)

                    risk_logit = (
                        -3.65
                        + 1.95 * vib_stress
                        + 1.65 * thermal_stress
                        + 1.25 * pressure_stress
                        + 0.95 * moisture_stress
                        + 1.25 * pm_stress
                        + 1.35 * interaction_stress
                        + 0.40 * (shift_factor - 1.0) * 4.0
                    )
                    prob_fault = float(1.0 / (1.0 + np.exp(-risk_logit)))

                    # Determine downtime & reason (realistic plastics plant ~88-91% availability)
                    downtime_min = 0.0
                    downtime_reason = "Operação Normal"
                    if rng.random() < 0.16:
                        downtime_min = float(rng.uniform(22, 48))
                        downtime_reason = "Setup / Troca de Molde"
                    elif rng.random() < prob_fault * 0.82:
                        # Unplanned stop weighted by dominant physical cause
                        weights = np.array([
                            0.22 + vib_stress * 1.6 + pm_stress * 0.8,
                            0.18 + thermal_stress * 1.5,
                            0.18 + pressure_stress * 1.2 + moisture_stress * 1.0,
                            0.08,
                        ])
                        weights = weights / weights.sum()
                        downtime_reason = str(
                            rng.choice(
                                [
                                    "Falha Mecânica / Rolamento",
                                    "Desvio Térmico",
                                    "Ajuste de Qualidade / Refugo",
                                    "Falta de Material",
                                ],
                                p=weights,
                            )
                        )
                        downtime_min = float(np.clip(rng.gamma(3.0, 18.0), 18, 140))
                    elif rng.random() < 0.06:
                        downtime_reason = "Falta de Material"
                        downtime_min = float(rng.uniform(14, 32))

                    run_min = max(45.0, planned_min - downtime_min)

                    # Cycle time slows down slightly with wear / thermal drift (~88-90% performance)
                    actual_cycle_sec = float(
                        m["ideal_cycle_sec"]
                        * (1.06 + 0.06 * wear_index + 0.03 * thermal_stress + rng.uniform(0.0, 0.08))
                    )
                    total_units = int(max(30, round((run_min * 60.0) / actual_cycle_sec)))

                    # Scrap rate driven by thermal, pressure, moisture, vibration, shift (~2.6-3.4% overall)
                    base_scrap = 0.017 * shift_factor
                    scrap_rate = float(
                        np.clip(
                            base_scrap
                            + 0.020 * thermal_stress
                            + 0.015 * pressure_stress
                            + 0.013 * moisture_stress
                            + 0.016 * vib_stress
                            + 0.018 * interaction_stress
                            + rng.normal(0.0, 0.0045),
                            0.005,
                            0.18,
                        )
                    )
                    scrap_units = int(rng.binomial(total_units, scrap_rate))

                    rows.append(
                        {
                            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                            "day_index": d,
                            "line_id": m["line_id"],
                            "machine_id": m["machine_id"],
                            "machine_type": m["machine_type"],
                            "shift": shift_name,
                            "planned_time_min": planned_min,
                            "downtime_min": round(downtime_min, 2),
                            "downtime_reason": downtime_reason,
                            "ideal_cycle_sec": m["ideal_cycle_sec"],
                            "actual_cycle_sec": round(actual_cycle_sec, 2),
                            "total_units": total_units,
                            "scrap_units": scrap_units,
                            "unit_material_cost_usd": m["unit_cost_usd"],
                            "barrel_temp_c": round(barrel_temp, 2),
                            "temp_deviation_c": round(abs(temp_drift), 2),
                            "injection_pressure_bar": round(pressure_bar, 2),
                            "pressure_deviation_bar": round(abs(pressure_dev), 2),
                            "vibration_mm_s": round(vibration, 2),
                            "humidity_pct": round(humidity, 1),
                            "hours_since_pm": round(hours_since_pm, 1),
                        }
                    )

                    hours_since_pm += 4.0

    df = pd.DataFrame(rows)
    df["scrap_rate_pct"] = (df["scrap_units"] / df["total_units"]) * 100.0
    # Target: predict high-risk event (unplanned mechanical/thermal/quality stop OR scrap > 4.2%)
    df["high_risk_event"] = (
        (
            (df["downtime_min"] >= 20.0)
            & (~df["downtime_reason"].isin(["Operação Normal", "Setup / Troca de Molde", "Falta de Material"]))
        )
        | (df["scrap_rate_pct"] >= 4.2)
    ).astype(int)
    return df


def main() -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    df = generate_dataset(days=180)
    csv_path = os.path.join(data_dir, "production_telemetry.csv")
    db_path = os.path.join(data_dir, "plantops.db")

    df.to_csv(csv_path, index=False)
    with sqlite3.connect(db_path) as conn:
        df.to_sql("production_telemetry", conn, if_exists="replace", index=False)

    print(
        f"Generated {len(df):,} production batches across {df['machine_id'].nunique()} machines. "
        f"High-risk event rate: {df['high_risk_event'].mean()*100:.2f}%"
    )


if __name__ == "__main__":
    main()
