-- PlantOps AI — Reproducible Industrial OEE, Scrap & Downtime Pareto Queries
-- Compatible with SQLite & PostgreSQL

-- 1. Plant-wide and Machine-level OEE (Availability x Performance x Quality)
WITH machine_agg AS (
    SELECT
        line_id,
        machine_id,
        machine_type,
        shift,
        COUNT(*) AS batches,
        SUM(planned_time_min) AS total_planned_min,
        SUM(downtime_min) AS total_downtime_min,
        SUM(planned_time_min - downtime_min) AS total_run_min,
        SUM(total_units) AS total_units,
        SUM(scrap_units) AS total_scrap_units,
        SUM(total_units - scrap_units) AS total_good_units,
        SUM(total_units * ideal_cycle_sec / 60.0) AS ideal_run_min,
        SUM(scrap_units * unit_material_cost_usd) AS scrap_cost_usd,
        SUM(CASE WHEN downtime_min > 0 AND downtime_reason != 'Setup / Troca de Molde' THEN 1 ELSE 0 END) AS unplanned_stops,
        SUM(CASE WHEN downtime_reason != 'Setup / Troca de Molde' THEN downtime_min ELSE 0 END) AS unplanned_downtime_min,
        AVG(vibration_mm_s) AS avg_vibration,
        AVG(barrel_temp_c) AS avg_temp_c,
        AVG(hours_since_pm) AS avg_hours_since_pm
    FROM production_telemetry
    GROUP BY line_id, machine_id, machine_type, shift
)
SELECT
    line_id,
    machine_id,
    machine_type,
    shift,
    batches,
    ROUND(100.0 * CAST(total_run_min AS REAL) / NULLIF(total_planned_min, 0), 2) AS availability_pct,
    ROUND(100.0 * MIN(1.0, CAST(ideal_run_min AS REAL) / NULLIF(total_run_min, 0)), 2) AS performance_pct,
    ROUND(100.0 * CAST(total_good_units AS REAL) / NULLIF(total_units, 0), 2) AS quality_pct,
    ROUND(
        100.0
        * (CAST(total_run_min AS REAL) / NULLIF(total_planned_min, 0))
        * MIN(1.0, CAST(ideal_run_min AS REAL) / NULLIF(total_run_min, 0))
        * (CAST(total_good_units AS REAL) / NULLIF(total_units, 0)),
        2
    ) AS oee_pct,
    ROUND(100.0 * CAST(total_scrap_units AS REAL) / NULLIF(total_units, 0), 2) AS scrap_rate_pct,
    total_units,
    total_scrap_units,
    ROUND(scrap_cost_usd, 2) AS scrap_cost_usd,
    ROUND(total_downtime_min, 1) AS total_downtime_min,
    unplanned_stops,
    ROUND(CAST(unplanned_downtime_min AS REAL) / NULLIF(unplanned_stops, 0), 1) AS mttr_min,
    ROUND(avg_vibration, 2) AS avg_vibration,
    ROUND(avg_temp_c, 1) AS avg_temp_c,
    ROUND(avg_hours_since_pm, 1) AS avg_hours_since_pm
FROM machine_agg
ORDER BY line_id, machine_id, shift;
