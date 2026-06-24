# สรุป Workflow ML Version 2 (Aligned 7-Day)

สรุป workflow ของ ML Version 2 ทั้งหมด ตั้งแต่การสร้าง dataset ชุดใหม่จนถึงผลลัพธ์

---

## ปัญหาของ V1 ที่ V2 มาแก้

V1 สร้าง label `fault_to_failure_flag` จากการสุ่ม sigmoid (Bernoulli draw) ที่**ไม่ผูกกับวันที่ maintenance จริง** → ML problem ไม่สอดคล้องกัน (label เป็น noise) V2 รื้อใหม่ให้ label ผูกกับ horizon จริง 0–7 วัน

---

## ขั้นที่ 1 — สร้าง dataset ชุดใหม่ (`src/simulate_aligned_7d_dataset.py`)

สร้างข้อมูลที่ "internally consistent" จาก `training_dataset.csv` เดิม:

- **คำนวณ degradation pressure** ของแต่ละ asset `(span_id, component)` จาก: อายุการใช้งานสมมติของ component, อายุปัจจุบันตั้งแต่ติดตั้ง, health index, แนวโน้มเสื่อม (HI_trend), ประวัติ fault, สภาพแวดล้อม, และ weather stress จากพยากรณ์
- **สุ่มเหตุการณ์ failure** จาก pressure นั้น โดย calibrate ให้ได้ positive rate ~10%
- เซ็ต `maintenance_date`, `event_occurred`, `maintenance_period_days`, `fault_to_failure_flag` ให้สอดคล้องกัน
- พารามิเตอร์: `HORIZON_DAYS = 7`, `TARGET_POSITIVE_RATE = 0.10`, `RANDOM_STATE = 42`, `OBSERVATION_END = 2025-03-31`
- **อายุ component สมมติ** (min/mode/max ปี): Conductor 40/60/80, Damper 15/22/30, Spacer 20/30/40, Insulator 30/50/80, Fittings 25/38/50, Arrester 10/15/20

> ⚠️ 10% เป็น **เป้า calibrate class-balance ไม่ใช่อัตราพังจริงในโลกจริง**

**Output:** `data/training_dataset_aligned_7d.csv`, `transmission_line_maintenance_data_aligned_7d.csv`, `aligned_7d_dataset_summary.csv`, `component_lifetime_assumptions.csv`

---

## ขั้นที่ 2 — ML Pipeline (`src/ml_pipeline_v2.py`)

Flow: `load_source → validate_alignment → clean_for_ml → split_train_test → define_features → build_preprocessor → fit_candidates → refit_best_models → test predictions → report`

### 2.1 Target & validation
- Target = `fault_to_failure_flag = 1` เฉพาะเมื่อ maintenance/failure เกิดภายใน **0–7 วันหลัง `forecast_date`**
- `validate_alignment` ตรวจว่า label สอดคล้อง 100% (positive_not_event, positive_not_within_horizon, within_horizon_not_positive, forecast_after_observed_end ต้องเป็น 0 ทั้งหมด) — ถ้าไม่ผ่าน raise error

### 2.2 Dataset & split
- 35,524 แถว, positive 3,547 (9.98%)
- Time-based split ที่ `2024-03-31`: train 28,990 (9.35% pos) / test 6,534 (12.78% pos)

### 2.3 ตัด columns
- **Leakage drop:** maintenance_date, maintenance_period_days, event_occurred, failure_mode, failure_probability
- **Near-zero-variance drop:** structure_encroachment, encroachment_caused_trip
- **กันออกจาก features (ID/date):** span_id, line_id, tower_id, event_id, installation_date, forecast_date, age_at_forecast_days

### 2.4 Preprocessing — `ColumnTransformer`
- Numeric → `StandardScaler`
- Categorical (8 ตัว: component, event_type, coastal_proximity, pollution_severity, encroachment_severity, fault_type_most_common, HI_class_last, region) → `OneHotEncoder(handle_unknown="ignore")`
- fit บน train slice 90% เท่านั้น

### 2.5 Tuning ด้วย Optuna โดยใช้ AUPRC (จุดต่างหลักจาก V1)
- แบ่ง val slice 10% (stratified) ออกจาก train
- ทุน 3 family: RandomForest, XGBoost, LightGBM แต่ละตัวมี TPESampler(seed=42)
- XGB/LightGBM early-stop 25 รอบบน val
- **AUPRC เป็น threshold-independent** ใช้เลือก model/config; ส่วน threshold สำหรับทำนาย binary เลือกทีหลังด้วย F1 sweep (`np.arange(0.01, 0.51, 0.01)`)
- Class imbalance: RF `class_weight` (tuned), XGB `scale_pos_weight = neg/pos`, LightGBM `class_weight="balanced"`
- `OPTUNA_TRIALS_PER_FAMILY` default 20 (รันล่าสุดในรายงานใช้ 10)

### 2.6 Refit
เอา best params มา refit บน train เต็ม; XGB/LightGBM ใช้ `best_iteration` จาก early-stop เป็น `n_estimators`

### 2.7 เลือก primary
= model ที่ **test AUPRC สูงสุด**

---

## ขั้นที่ 3 — Diagnostic plots (`src/plot_ml_v2_diagnostics.py`)

โหลด preprocessor + primary (RF) model แล้วสร้างกราฟ presentation พร้อม label อ่านง่าย:
- `plot_target_distribution` → `ml_v2_target_distribution.png`
- `plot_feature_importance` (รวม importance กลับไป source feature, top 25) → `ml_v2_feature_importance_hbar.png`
- `plot_shap_beeswarm` (TreeExplainer, positive class, sample 1,200 แถว) → `ml_v2_shap_beeswarm.png`

---

## ผลลัพธ์ (test set 6,534 แถว) — จาก `ml_v2_aligned_7d_report.md`

| Model | Threshold | AUPRC | ROC-AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|---|
| **RandomForest (primary)** | 0.49 | **0.2208** | 0.6725 | 0.2929 | 0.1823 | 0.7437 |
| LightGBM | 0.50 | 0.2119 | 0.6696 | 0.2917 | 0.1801 | 0.7677 |
| XGBoost | 0.47 | 0.2108 | 0.6715 | 0.2872 | 0.1749 | **0.8024** |

- **Primary = RandomForest** (test AUPRC สูงสุด) — แม้ตอน validation LightGBM นำ (0.1443) แต่บน test RF ชนะ
- ROC-AUC ทั้งสามอยู่ ~0.67 (target ยัง noisy, ตัวทำนายเดี่ยวที่แรงสุด `HI_score_last` มี r≈0.11 เท่านั้น)
- **Top correlations กับ target:** HI_score_last (0.109) > age_at_forecast_years (0.064) > HI_trend_per_year (0.060) > total_outage_events (0.054) → กลุ่ม health/อายุ/ประวัติ fault เด่นกว่า weather forecast

**Artifacts ที่เซฟ:** `models/{rf,xgboost,lightgbm}_model_v2_aligned_7d.pkl`, `preprocessor_v2_aligned_7d.pkl`, `thresholds_v2_aligned_7d.json` (RF 0.49 / XGB 0.47 / LightGBM 0.50)

---

## สรุปความต่างหลัก V1 → V2

| | V1 | V2 |
|---|---|---|
| Label | sigmoid draw ไม่ผูกวันที่ | horizon จริง 0–7 วันหลัง forecast |
| Tuning | hyperparameter fix | **Optuna ด้วย AUPRC** |
| Metric เลือกโมเดล | F1/ROC-AUC | **AUPRC** (เหมาะกับ rare event) |
| Diagnostics | feature importance | + **SHAP beeswarm** |
| Primary | RandomForest (เน้น recall) | RandomForest (test AUPRC สูงสุด) |

---

## ไฟล์ที่เกี่ยวข้อง

**โค้ด**
- `src/simulate_aligned_7d_dataset.py` — สร้าง dataset ชุดใหม่
- `src/ml_pipeline_v2.py` — ML pipeline หลัก
- `src/plot_ml_v2_diagnostics.py` — กราฟ diagnostic

**Data**
- `data/training_dataset_aligned_7d.csv`, `data/train_v2_aligned_7d.csv`, `data/test_v2_aligned_7d.csv`

**Models**
- `models/{rf,xgboost,lightgbm}_model_v2_aligned_7d.pkl`, `preprocessor_v2_aligned_7d.pkl`, `thresholds_v2_aligned_7d.json`

**Outputs**
- `ml_v2_aligned_7d_report.md` (+ `outputs/tables/ml_v2_aligned_7d_report.md`)
- `outputs/tables/ml_model_comparison_v2_aligned_7d.csv`, `optuna_trials_v2_aligned_7d.csv`, `test_predictions_v2_aligned_7d.csv`, `precision_recall_thresholds_v2_aligned_7d.csv`
- `outputs/figures/ml_v2_*.png`
