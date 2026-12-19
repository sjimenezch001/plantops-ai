"""Execute SQL OEE KPIs, train & benchmark ML models chronologically, and export real JSON for the web demo."""
from __future__ import annotations

import json
import os
import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_FEATURES = [
    "temp_deviation_c",
    "pressure_deviation_bar",
    "vibration_mm_s",
    "humidity_pct",
    "hours_since_pm",
]
CAT_FEATURES = ["machine_id", "shift"]

FEATURE_LABELS = {
    "vibration_mm_s": {"pt": "Vibração RMS (mm/s)", "en": "RMS Vibration (mm/s)", "es": "Vibración RMS (mm/s)"},
    "temp_deviation_c": {"pt": "Desvio Térmico (°C)", "en": "Thermal Deviation (°C)", "es": "Desviación Térmica (°C)"},
    "hours_since_pm": {"pt": "Horas desde Manutenção Prev.", "en": "Hours Since Prev. Maint.", "es": "Horas desde Mant. Prev."},
    "pressure_deviation_bar": {"pt": "Desvio de Pressão (bar)", "en": "Pressure Deviation (bar)", "es": "Desviación de Presión (bar)"},
    "humidity_pct": {"pt": "Umidade da Resina/Ambiente (%)", "en": "Resin/Ambient Humidity (%)", "es": "Humedad de Resina/Ambiente (%)"},
    "shift": {"pt": "Turno Operacional", "en": "Operational Shift", "es": "Turno Operacional"},
    "machine_id": {"pt": "Equipamento / Máquina", "en": "Machine ID", "es": "Equipo / Máquina"},
}


def run_sql_kpis(db_path: str, sql_path: str) -> dict:
    with sqlite3.connect(db_path) as conn:
        with open(sql_path, "r", encoding="utf-8") as f:
            kpi_query = f.read()
        by_machine_shift = pd.read_sql_query(kpi_query, conn)

        pareto = pd.read_sql_query(
            """
            SELECT
                downtime_reason,
                COUNT(*) AS events,
                ROUND(SUM(downtime_min), 1) AS total_min
            FROM production_telemetry
            WHERE downtime_min > 0
            GROUP BY downtime_reason
            ORDER BY total_min DESC
            """,
            conn,
        )
        total_dt = float(pareto["total_min"].sum())
        pareto["share_pct"] = (pareto["total_min"] / total_dt * 100.0).round(1)
        pareto["cum_pct"] = pareto["share_pct"].cumsum().round(1)

        monthly = pd.read_sql_query(
            """
            SELECT
                SUBSTR(timestamp, 1, 7) AS month,
                ROUND(100.0 * SUM(planned_time_min - downtime_min) / SUM(planned_time_min), 1) AS availability_pct,
                ROUND(100.0 * SUM(total_units - scrap_units) / SUM(total_units), 1) AS quality_pct,
                ROUND(100.0 * SUM(scrap_units) / SUM(total_units), 2) AS scrap_rate_pct,
                ROUND(SUM(scrap_units * unit_material_cost_usd), 0) AS scrap_cost_usd
            FROM production_telemetry
            GROUP BY SUBSTR(timestamp, 1, 7)
            ORDER BY month
            """,
            conn,
        )

    return {
        "by_machine_shift": by_machine_shift,
        "pareto": pareto,
        "monthly": monthly,
    }


def train_and_evaluate(df: pd.DataFrame) -> dict:
    # Strict chronological 3-way split: 65% train, 15% validation (threshold tuning), 20% out-of-time test
    train_cut = int(df["day_index"].quantile(0.65))
    val_cut = int(df["day_index"].quantile(0.80))
    train_df = df[df["day_index"] <= train_cut].copy()
    val_df = df[(df["day_index"] > train_cut) & (df["day_index"] <= val_cut)].copy()
    test_df = df[df["day_index"] > val_cut].copy()

    X_train = train_df[NUM_FEATURES + CAT_FEATURES]
    y_train = train_df["high_risk_event"]
    X_val = val_df[NUM_FEATURES + CAT_FEATURES]
    y_val = val_df["high_risk_event"]
    X_test = test_df[NUM_FEATURES + CAT_FEATURES]
    y_test = test_df["high_risk_event"]

    pre_dense = ColumnTransformer(
        [
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ]
    )

    models = {
        "Logistic Regression": Pipeline(
            [
                ("pre", pre_dense),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("pre", pre_dense),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=260,
                        max_depth=12,
                        min_samples_leaf=5,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("pre", pre_dense),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=220,
                        max_depth=6,
                        learning_rate=0.05,
                        l2_regularization=1.2,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    benchmarks = []
    best_name = ""
    best_pr_auc = -1.0
    best_pipeline = None
    best_probs = None
    best_threshold = 0.50

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        val_probs = pipe.predict_proba(X_val)[:, 1]
        # Calibrate decision threshold on chronological validation set to maximize F1
        best_thr, best_val_f1 = 0.50, -1.0
        for thr in np.linspace(0.25, 0.85, 61):
            vf1 = float(f1_score(y_val, (val_probs >= thr).astype(int), zero_division=0))
            if vf1 > best_val_f1:
                best_val_f1 = vf1
                best_thr = float(thr)

        probs = pipe.predict_proba(X_test)[:, 1]
        roc = float(roc_auc_score(y_test, probs))
        pr = float(average_precision_score(y_test, probs))

        preds = (probs >= best_thr).astype(int)
        rec = float(recall_score(y_test, preds))
        prec = float(precision_score(y_test, preds))
        f1 = float(f1_score(y_test, preds))

        benchmarks.append(
            {
                "model": name,
                "roc_auc": round(roc, 3),
                "pr_auc": round(pr, 3),
                "recall": round(rec, 3),
                "precision": round(prec, 3),
                "f1": round(f1, 3),
                "threshold": round(best_thr, 2),
            }
        )
        if pr > best_pr_auc:
            best_pr_auc = pr
            best_name = name
            best_pipeline = pipe
            best_probs = probs
            best_threshold = best_thr

    # Permutation importance on out-of-time test set (raw feature level — clean & interpretable)
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        n_repeats=10,
        scoring="average_precision",
        random_state=42,
        n_jobs=-1,
    )
    raw_imp = np.maximum(0.0, perm.importances_mean)
    norm_imp = raw_imp / (raw_imp.sum() if raw_imp.sum() > 0 else 1.0)
    feature_importance = []
    for col, val in sorted(zip(NUM_FEATURES + CAT_FEATURES, norm_imp), key=lambda x: x[1], reverse=True):
        feature_importance.append(
            {
                "feature": col,
                "label": FEATURE_LABELS[col],
                "importance_pct": round(float(val) * 100.0, 1),
            }
        )

    # Latest 7-day machine risk radar from test predictions
    test_df["risk_prob"] = best_probs
    recent_cut = test_df["day_index"].max() - 6
    recent = test_df[test_df["day_index"] >= recent_cut]
    machine_radar = []
    for (line_id, machine_id, machine_type), grp in recent.groupby(["line_id", "machine_id", "machine_type"]):
        avg_risk = float(grp["risk_prob"].mean()) * 100.0
        max_risk = float(grp["risk_prob"].max()) * 100.0
        # Identify dominant current risk driver for that machine
        driver_scores = {
            "vibration_mm_s": float(grp["vibration_mm_s"].mean()) / 4.0,
            "temp_deviation_c": float(grp["temp_deviation_c"].mean()) / 5.0,
            "hours_since_pm": float(grp["hours_since_pm"].mean()) / 320.0,
            "pressure_deviation_bar": float(grp["pressure_deviation_bar"].mean()) / 6.0,
            "humidity_pct": max(0.0, float(grp["humidity_pct"].mean()) - 55.0) / 25.0,
        }
        top_driver = max(driver_scores, key=driver_scores.get)
        status = "CRITICAL" if avg_risk >= 48 else "WATCH" if avg_risk >= 30 else "HEALTHY"
        machine_radar.append(
            {
                "line_id": line_id,
                "machine_id": machine_id,
                "machine_type": machine_type,
                "avg_risk_pct": round(avg_risk, 1),
                "peak_risk_pct": round(max_risk, 1),
                "status": status,
                "avg_vibration": round(float(grp["vibration_mm_s"].mean()), 2),
                "avg_temp_dev": round(float(grp["temp_deviation_c"].mean()), 2),
                "hours_since_pm": round(float(grp["hours_since_pm"].mean()), 0),
                "scrap_rate_pct": round(float(grp["scrap_units"].sum() / grp["total_units"].sum()) * 100.0, 2),
                "top_driver": FEATURE_LABELS[top_driver],
            }
        )
    machine_radar.sort(key=lambda x: x["avg_risk_pct"], reverse=True)

    # Conservative ROI simulation:
    # Assume acting on calibrated alerts prevents 35% of scrap cost + $220/hr unplanned downtime cost on caught events
    caught_mask = (test_df["high_risk_event"] == 1) & (test_df["risk_prob"] >= best_threshold)
    test_days = int(test_df["day_index"].nunique())
    caught_scrap_cost = float((test_df.loc[caught_mask, "scrap_units"] * test_df.loc[caught_mask, "unit_material_cost_usd"]).sum())
    caught_dt_hours = float(test_df.loc[caught_mask, "downtime_min"].sum()) / 60.0
    annual_factor = 365.0 / max(1, test_days)
    est_annual_savings_usd = round((caught_scrap_cost * 0.35 + caught_dt_hours * 220.0 * 0.35) * annual_factor)

    return {
        "train_batches": int(len(train_df) + len(val_df)),
        "test_batches": int(len(test_df)),
        "positive_rate_pct": round(float(df["high_risk_event"].mean()) * 100.0, 2),
        "best_model": best_name,
        "decision_threshold": round(best_threshold, 2),
        "benchmarks": benchmarks,
        "feature_importance": feature_importance,
        "machine_radar": machine_radar,
        "est_annual_savings_usd": int(est_annual_savings_usd),
    }


def main() -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_path = os.path.join(base_dir, "data", "plantops.db")
    sql_path = os.path.join(base_dir, "sql", "oee_and_scrap_kpis.sql")
    out_path = os.path.join(base_dir, "outputs", "plantops_web_data.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM production_telemetry", conn)

    sql_res = run_sql_kpis(db_path, sql_path)
    ml_res = train_and_evaluate(df)

    total_planned = float(df["planned_time_min"].sum())
    total_down = float(df["downtime_min"].sum())
    total_run = total_planned - total_down
    total_units = int(df["total_units"].sum())
    total_scrap = int(df["scrap_units"].sum())
    ideal_run = float((df["total_units"] * df["ideal_cycle_sec"] / 60.0).sum())

    avail = total_run / total_planned
    perf = min(1.0, ideal_run / total_run)
    qual = (total_units - total_scrap) / total_units
    oee = avail * perf * qual
    total_scrap_cost = float((df["scrap_units"] * df["unit_material_cost_usd"]).sum())

    payload = {
        "meta": {
            "total_batches": int(len(df)),
            "days_analyzed": int(df["day_index"].nunique()),
            "machines_count": int(df["machine_id"].nunique()),
            "lines": sorted(df["line_id"].unique().tolist()),
            "shifts": sorted(df["shift"].unique().tolist()),
        },
        "overall": {
            "oee_pct": round(oee * 100.0, 1),
            "availability_pct": round(avail * 100.0, 1),
            "performance_pct": round(perf * 100.0, 1),
            "quality_pct": round(qual * 100.0, 1),
            "scrap_rate_pct": round((total_scrap / total_units) * 100.0, 2),
            "total_units": total_units,
            "total_scrap_units": total_scrap,
            "scrap_cost_6m_usd": round(total_scrap_cost),
            "downtime_hours": round(total_down / 60.0, 1),
        },
        "by_machine_shift": sql_res["by_machine_shift"].to_dict(orient="records"),
        "pareto": sql_res["pareto"].to_dict(orient="records"),
        "monthly": sql_res["monthly"].to_dict(orient="records"),
        "ml": ml_res,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("=== PlantOps AI Real Pipeline Summary ===")
    print(f"Overall OEE: {payload['overall']['oee_pct']}% (A={payload['overall']['availability_pct']}% P={payload['overall']['performance_pct']}% Q={payload['overall']['quality_pct']}%)")
    print(f"Scrap rate: {payload['overall']['scrap_rate_pct']}% | 6-month scrap cost: US$ {payload['overall']['scrap_cost_6m_usd']:,}")
    print(f"Best ML model: {ml_res['best_model']} | Benchmarks: {ml_res['benchmarks']}")
    print(f"Est. annual preventive savings: US$ {ml_res['est_annual_savings_usd']:,}")
    print(f"Saved JSON to: {out_path}")


if __name__ == "__main__":
    main()
