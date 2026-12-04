"""Revenue prediction (Linear Regression & Random Forest) and next-year regional outlook."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


MODEL_OPTIONS = ("Linear Regression", "Random Forest Regression")


def _build_model(model_name: str, random_state: int = 42):
    if model_name == "Random Forest Regression":
        return RandomForestRegressor(n_estimators=120, max_depth=12, random_state=random_state, n_jobs=-1)
    return LinearRegression()


def _prepare_time_order(series: pd.Series) -> Tuple[pd.Series, bool]:
    if pd.api.types.is_numeric_dtype(series):
        return series, False
    parsed = pd.to_datetime(series, errors="coerce")
    if parsed.notna().mean() > 0.7:
        return parsed, True
    return series.astype(str), False


def run_revenue_prediction(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    model_name: str = "Linear Regression",
    time_col: Optional[str] = None,
    test_size: float = 0.2,
    forecast_periods: int = 3,
    mode: str = "record",
    random_state: int = 42,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Train and evaluate Linear Regression or Random Forest Regression without data leakage."""
    if mode == "timeseries_agg":
        if not time_col or time_col not in df.columns:
            return None, "Mode deret waktu membutuhkan kolom waktu/periode."

        work = df[[time_col, target_col]].copy()
        work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
        work = work.dropna(subset=[time_col, target_col])
        if work.empty:
            return None, "Tidak ada data valid untuk prediksi deret waktu."

        key_s, is_dt = _prepare_time_order(work[time_col])
        work["_key"] = key_s
        work["Periode"] = work["_key"].dt.to_period("M").astype(str) if is_dt else work["_key"]

        agg = work.groupby("Periode", as_index=False)[target_col].sum().sort_values("Periode").reset_index(drop=True)
        if len(agg) < 5:
            return None, f"Minimal 5 periode unik diperlukan (ditemukan {len(agg)} periode)."

        agg["time_idx"] = np.arange(len(agg))
        agg["lag_1"] = agg[target_col].shift(1).bfill()
        agg["rolling_mean_2"] = agg[target_col].shift(1).rolling(2, min_periods=1).mean().bfill()

        feats = ["time_idx", "lag_1", "rolling_mean_2"]
        split_idx = min(len(agg) - 1, max(2, int(len(agg) * (1.0 - test_size))))
        train_df, test_df = agg.iloc[:split_idx], agg.iloc[split_idx:]

        model = _build_model(model_name, random_state)
        model.fit(train_df[feats], train_df[target_col])
        y_pred_test = model.predict(test_df[feats])
        y_true_test = test_df[target_col].values

        mae = float(mean_absolute_error(y_true_test, y_pred_test))
        rmse = float(np.sqrt(mean_squared_error(y_true_test, y_pred_test)))
        r2 = float(r2_score(y_true_test, y_pred_test)) if len(y_true_test) >= 2 else 0.0

        eval_df = test_df[["Periode", target_col]].rename(columns={target_col: "Aktual"}).copy()
        eval_df["Prediksi"] = y_pred_test
        eval_df["Selisih"] = eval_df["Aktual"] - eval_df["Prediksi"]

        full_model = _build_model(model_name, random_state)
        full_model.fit(agg[feats], agg[target_col])

        history_vals = agg[target_col].tolist()
        last_idx = int(agg["time_idx"].iloc[-1])
        last_p = agg["Periode"].iloc[-1]
        is_int_p = isinstance(last_p, (int, np.integer)) or (isinstance(last_p, float) and float(last_p).is_integer())

        future_rows = []
        for step in range(1, forecast_periods + 1):
            lag_1 = history_vals[-1]
            roll_2 = float(np.mean(history_vals[-2:])) if len(history_vals) >= 2 else lag_1
            x_next = pd.DataFrame([{"time_idx": last_idx + step, "lag_1": lag_1, "rolling_mean_2": roll_2}])
            pred_val = float(full_model.predict(x_next)[0])
            history_vals.append(pred_val)
            next_label = int(last_p) + step if is_int_p else f"Prediksi +{step}"
            future_rows.append({"Periode": str(next_label), "Prediksi_Masa_Depan": pred_val})

        return {
            "mode": "timeseries_agg",
            "model_name": model_name,
            "split_strategy": "Chronological Time-Series Split (Tanpa Data Leakage)",
            "train_size": len(train_df),
            "test_size": len(test_df),
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "eval_df": eval_df,
            "future_df": pd.DataFrame(future_rows),
            "feature_importance": None,
        }, None

    # Record-level mode
    clean_features = [c for c in feature_cols if c != target_col and c in df.columns]
    if not clean_features:
        return None, "Pilih minimal 1 variabel prediktor numerik selain variabel target."

    cols_needed = clean_features + [target_col]
    if time_col and time_col in df.columns and time_col not in cols_needed:
        cols_needed.append(time_col)

    work = df[cols_needed].copy()
    for c in clean_features + [target_col]:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    work = work.dropna(subset=clean_features + [target_col]).reset_index(drop=True)

    if len(work) < 10:
        return None, f"Data valid terlalu sedikit ({len(work)} baris). Minimal 10 baris diperlukan."

    use_time_split = bool(time_col and time_col in work.columns)
    if use_time_split:
        key_s, _ = _prepare_time_order(work[time_col])
        work["_sort_key"] = key_s
        work = work.sort_values("_sort_key").reset_index(drop=True)
        split_idx = min(len(work) - 1, max(5, int(len(work) * (1.0 - test_size))))
        train_df, test_df = work.iloc[:split_idx], work.iloc[split_idx:]
        X_train, y_train = train_df[clean_features], train_df[target_col]
        X_test, y_test = test_df[clean_features], test_df[target_col]
        split_strategy = f"Chronological Split berdasarkan '{time_col}' (Tanpa Data Leakage)"
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            work[clean_features], work[target_col], test_size=test_size, random_state=random_state
        )
        test_df = work.loc[X_test.index]
        split_strategy = "Random Train/Test Split (Data non-deret waktu)"

    model = _build_model(model_name, random_state)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    eval_df = pd.DataFrame(
        {
            "Index": test_df.index,
            "Aktual": y_test.values,
            "Prediksi": y_pred,
            "Selisih": y_test.values - y_pred,
        }
    )
    if use_time_split:
        eval_df[time_col] = test_df[time_col].values

    feat_imp = None
    if hasattr(model, "feature_importances_"):
        feat_imp = pd.DataFrame({"Fitur": clean_features, "Importance": model.feature_importances_}).sort_values("Importance", ascending=False)
    elif hasattr(model, "coef_"):
        feat_imp = pd.DataFrame({"Fitur": clean_features, "Koefisien": model.coef_}).sort_values("Koefisien", key=abs, ascending=False)

    return {
        "mode": "record",
        "model_name": model_name,
        "split_strategy": split_strategy,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2": float(r2_score(y_test, y_pred)),
        "eval_df": eval_df,
        "future_df": None,
        "feature_importance": feat_imp,
    }, None


def _forecast_next_step(series_vals: np.ndarray, model_name: str = "Linear Regression") -> float:
    n = len(series_vals)
    if n == 1:
        return float(series_vals[0])
    if n == 2 or model_name == "Linear Regression" or n < 5:
        x_idx = np.arange(n).reshape(-1, 1)
        m = LinearRegression().fit(x_idx, series_vals)
        return float(m.predict(np.array([[n]]))[0])

    df_tmp = pd.DataFrame({"y": series_vals, "time_idx": np.arange(n)})
    df_tmp["lag_1"] = df_tmp["y"].shift(1).bfill()
    df_tmp["rolling_mean_2"] = df_tmp["y"].shift(1).rolling(2, min_periods=1).mean().bfill()
    feats = ["time_idx", "lag_1", "rolling_mean_2"]
    m = _build_model(model_name).fit(df_tmp[feats], df_tmp["y"])
    x_next = pd.DataFrame([{"time_idx": n, "lag_1": float(series_vals[-1]), "rolling_mean_2": float(np.mean(series_vals[-2:]))}])
    return float(m.predict(x_next)[0])


def analyze_next_year_outlook(
    df: pd.DataFrame,
    revenue_col: str,
    time_col: Optional[str],
    region_col: Optional[str] = None,
    model_name: str = "Linear Regression",
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Project whether next year's revenue (overall and per region) will rise (NAIK) or fall (TURUN)."""
    if not time_col or time_col not in df.columns:
        return None, "Kolom waktu/tahun tidak tersedia pada dataset untuk proyeksi tahun depan."

    cols = [time_col, revenue_col] + ([region_col] if region_col and region_col in df.columns else [])
    work = df[cols].copy()
    work[revenue_col] = pd.to_numeric(work[revenue_col], errors="coerce")
    work = work.dropna(subset=[time_col, revenue_col])
    if work.empty:
        return None, "Tidak ada data valid untuk proyeksi."

    key_s, is_dt = _prepare_time_order(work[time_col])
    work["_key"] = key_s
    work["Periode"] = work["_key"].dt.year if is_dt else work["_key"]

    agg = work.groupby("Periode", as_index=False)[revenue_col].sum().sort_values("Periode").reset_index(drop=True)
    if len(agg) < 2:
        return None, f"Minimal 2 periode/tahun historis diperlukan (saat ini: {len(agg)})."

    last_period = agg["Periode"].iloc[-1]
    is_int_p = isinstance(last_period, (int, np.integer)) or (isinstance(last_period, float) and float(last_period).is_integer())
    next_period = int(last_period) + 1 if is_int_p else "Tahun Depan"

    vals = agg[revenue_col].values.astype(float)
    last_rev = float(vals[-1])
    pred_rev = max(0.0, _forecast_next_step(vals, model_name=model_name))
    diff_nominal = pred_rev - last_rev
    diff_pct = (diff_nominal / abs(last_rev) * 100.0) if last_rev != 0 else 0.0
    direction = "NAIK" if diff_pct > 0.5 else ("TURUN" if diff_pct < -0.5 else "STABIL")

    hist_df = agg.rename(columns={revenue_col: "Pendapatan"}).copy()
    hist_df["Jenis"] = "Data Aktual"
    hist_df["Periode"] = hist_df["Periode"].astype(str)
    combined_df = pd.concat(
        [hist_df, pd.DataFrame([{"Periode": str(next_period), "Pendapatan": pred_rev, "Jenis": f"Proyeksi {next_period}"}])],
        ignore_index=True,
    )

    region_outlook_df = None
    if region_col and region_col in work.columns:
        reg_rows = []
        for reg_name, grp in work.groupby(region_col):
            reg_agg = grp.groupby("Periode", as_index=False)[revenue_col].sum().sort_values("Periode")
            if len(reg_agg) < 2:
                continue
            r_vals = reg_agg[revenue_col].values.astype(float)
            r_last = float(r_vals[-1])
            r_pred = max(0.0, _forecast_next_step(r_vals, model_name=model_name))
            r_diff = r_pred - r_last
            r_pct = (r_diff / abs(r_last) * 100.0) if r_last != 0 else 0.0
            r_status = "NAIK" if r_pct > 0.5 else ("TURUN" if r_pct < -0.5 else "STABIL")
            reg_rows.append(
                {
                    region_col: reg_name,
                    f"Aktual_{last_period}": r_last,
                    f"Proyeksi_{next_period}": r_pred,
                    "Perubahan_Nominal": r_diff,
                    "Perubahan_Pct": round(r_pct, 2),
                    "Status": r_status,
                }
            )
        if reg_rows:
            region_outlook_df = pd.DataFrame(reg_rows).sort_values("Perubahan_Pct", ascending=False).reset_index(drop=True)

    return {
        "last_period": str(last_period),
        "next_period": str(next_period),
        "last_revenue": last_rev,
        "predicted_revenue": pred_rev,
        "diff_nominal": diff_nominal,
        "diff_pct": round(diff_pct, 2),
        "direction": direction,
        "combined_df": combined_df,
        "region_outlook_df": region_outlook_df,
        "model_name": model_name,
    }, None

