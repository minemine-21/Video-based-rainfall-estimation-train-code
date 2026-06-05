from pathlib import Path
import numpy as np
import pandas as pd


def find_columns(df: pd.DataFrame) -> tuple[str, str, str]:
    normalized = {c.strip().lower(): c for c in df.columns}

    if "time" not in normalized:
        raise ValueError("CSV must contain a 'time' column.")

    pred_col = normalized.get("pred")
    if pred_col is None:
        raise ValueError("CSV must contain a 'pred' column.")

    true_col = normalized.get("true") or normalized.get("obs")
    if true_col is None:
        raise ValueError("CSV must contain either a 'true' or 'obs' column.")

    return normalized["time"], true_col, pred_col


def compute_mape(y_true: np.ndarray, y_pred: np.ndarray, min_true_for_mape: float) -> float:
    mask = (
        ~np.isnan(y_true)
        & ~np.isnan(y_pred)
        & (y_true != 0)
        & (y_true >= min_true_for_mape)
    )

    if mask.sum() == 0:
        return float("inf")

    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def load_and_prepare_csv(input_csv: Path) -> tuple[pd.DataFrame, str, str, str]:
    df = pd.read_csv(input_csv)
    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed", case=False)]

    time_col, true_col, pred_col = find_columns(df)

    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df[true_col] = pd.to_numeric(df[true_col], errors="coerce")
    df[pred_col] = pd.to_numeric(df[pred_col], errors="coerce")

    df = df.dropna(subset=[time_col, true_col, pred_col])
    df = df.sort_values(time_col).reset_index(drop=True)

    return df, time_col, true_col, pred_col


def find_best_shift(
    df: pd.DataFrame,
    time_col: str,
    true_col: str,
    pred_col: str,
    shift_candidates: list[int],
    min_true_for_mape: float,
) -> tuple[int, float, pd.DataFrame]:

    best_shift = 0
    best_mape = float("inf")
    best_df = None

    for shift in shift_candidates:
        temp_df = df[[time_col, true_col, pred_col]].copy()

        # ✅ 核心：基于索引的对齐（关键修改）
        temp_df["true_aligned"] = temp_df[true_col].shift(-shift)

        # 删除无效行（shift带来的边界NaN）
        temp_df = temp_df.dropna(subset=["true_aligned", pred_col])

        if temp_df.empty:
            continue

        mape = compute_mape(
            temp_df["true_aligned"].to_numpy(dtype=float),
            temp_df[pred_col].to_numpy(dtype=float),
            min_true_for_mape,
        )

        if mape < best_mape:
            best_mape = mape
            best_shift = shift
            best_df = temp_df

    if best_df is None:
        raise RuntimeError("Failed to find valid shift.")

    best_df = best_df.sort_values(time_col).reset_index(drop=True)

    # 计算逐点相对误差
    denom = best_df["true_aligned"].abs()
    best_df["relative_error"] = np.where(
        denom > 0,
        (best_df[pred_col] - best_df["true_aligned"]).abs() / denom,
        np.nan,
    )

    final_mape = compute_mape(
        best_df["true_aligned"].to_numpy(dtype=float),
        best_df[pred_col].to_numpy(dtype=float),
        min_true_for_mape,
    )

    return best_shift, final_mape, best_df


def aggregate_by_window(
    df: pd.DataFrame,
    time_col: str,
    true_col: str,
    pred_col: str,
    window_seconds: int,
    min_true_for_mape: float,
) -> tuple[pd.DataFrame, float]:

    if df.empty:
        raise ValueError("Empty dataframe.")

    # ✅ 更规范：使用时间重采样（论文推荐）
    df = df.set_index(time_col)

    rule = f"{window_seconds}s"

    agg_df = df.resample(rule).agg({
        true_col: "mean",
        pred_col: "mean"
    }).rename(columns={
        true_col: "true_mean",
        pred_col: "pred_mean"
    }).dropna().reset_index()

    # 相对误差
    denom = agg_df["true_mean"].abs()
    agg_df["relative_error"] = np.where(
        denom > 0,
        (agg_df["pred_mean"] - agg_df["true_mean"]).abs() / denom,
        np.nan,
    )

    mape = compute_mape(
        agg_df["true_mean"].to_numpy(dtype=float),
        agg_df["pred_mean"].to_numpy(dtype=float),
        min_true_for_mape,
    )

    return agg_df, mape


def main():
    # ===== 用户配置 =====
    input_csv = r"Rain_estimate\train_logs2\stage2_Val(12)_WRR23_Night_epoch10_MAPE44.49_MAE4.94_NSE-0.06_val_preds.csv"
    output_path = r"Rain_estimate\train_logs2\stage2_Val(12).csv"

    window_minutes = [5]

    # shift 单位：行（1行=15秒）
    shift_candidates = [0, -1, 1, -2, 2, -3, 3]

    min_true_for_mape = 6.0
    # ====================

    input_csv = Path(input_csv)
    output_target = Path(output_path)

    if not input_csv.exists():
        raise FileNotFoundError(f"{input_csv} not found")

    if output_target.suffix.lower() == ".csv":
        output_base_dir = output_target.parent
        prefix = output_target.stem
    else:
        output_base_dir = output_target
        prefix = input_csv.stem

    output_base_dir.mkdir(parents=True, exist_ok=True)

    df, time_col, true_col, pred_col = load_and_prepare_csv(input_csv)

    # ===== 找最优shift =====
    best_shift, best_mape, shifted_df = find_best_shift(
        df,
        time_col,
        true_col,
        pred_col,
        shift_candidates,
        min_true_for_mape,
    )

    shifted_csv = output_base_dir / f"{prefix}_shifted.csv"
    shifted_df.to_csv(shifted_csv, index=False, encoding="utf-8-sig")

    print(f"Best shift: {best_shift} rows")
    print(f"MAPE: {best_mape:.4f}%")
    print(f"Saved: {shifted_csv}")

    # ===== 聚合 =====
    for m in window_minutes:
        sec = m * 60

        agg_df, agg_mape = aggregate_by_window(
            shifted_df,
            time_col,
            "true_aligned",
            pred_col,
            sec,
            min_true_for_mape,
        )

        out_csv = output_base_dir / f"{prefix}_agg_{m}min.csv"
        agg_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

        print(f"{m}min MAPE: {agg_mape:.4f}%")
        print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
