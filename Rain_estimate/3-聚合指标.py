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
		raise ValueError("CSV must contain either a 'true' column or an 'obs' column.")

	return normalized["time"], true_col, pred_col


def aggregate_by_window(
	df: pd.DataFrame,
	time_col: str,
	true_col: str,
	pred_col: str,
	window_seconds: int,
) -> tuple[pd.DataFrame, float]:
	if df.empty:
		raise ValueError("Input dataframe is empty after preprocessing.")

	start_time = df[time_col].iloc[0]
	elapsed_seconds = (df[time_col] - start_time).dt.total_seconds()
	bucket = (elapsed_seconds // window_seconds).astype(int)

	grouped = (
		df.assign(bucket=bucket)
		.groupby("bucket", as_index=False)
		.agg(
			start_time=(time_col, "min"),
			end_time=(time_col, "max"),
			true_mean=(true_col, "mean"),
			pred_mean=(pred_col, "mean"),
			sample_count=(pred_col, "size"),
		)
	)

	denom = grouped["true_mean"].abs()
	grouped["relative_error"] = np.where(
		denom > 0,
		(grouped["pred_mean"] - grouped["true_mean"]).abs() / denom,
		np.nan,
	)

	mape = grouped["relative_error"].mean(skipna=True) * 100.0
	return grouped, float(mape)


def load_and_prepare_csv(input_csv: Path) -> pd.DataFrame:
	df = pd.read_csv(input_csv)

	# Drop auto-generated unnamed columns from trailing commas.
	df = df.loc[:, ~df.columns.str.contains(r"^Unnamed", case=False)]

	time_col, true_col, pred_col = find_columns(df)

	df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
	df[true_col] = pd.to_numeric(df[true_col], errors="coerce")
	df[pred_col] = pd.to_numeric(df[pred_col], errors="coerce")

	df = df.dropna(subset=[time_col, true_col, pred_col]).sort_values(time_col).reset_index(drop=True)
	return df


def main() -> None:
	# ===== 用户可直接修改的输入输出配置 =====

	input_csv = r"Rain_estimate\train_logs\stage2_Val(4)_1_WRR23_day_epoch4_MAPE40.42_MAE4.87_val_preds.csv"
	output_dir = r"Rain_estimate\train_logs\stage2_Val(4)_preds.csv"
	window_minutes = [2, 5]
	# ======================================

	input_csv = Path(input_csv)
	output_target = Path(output_dir)

	if output_target.suffix.lower() == ".csv":
		output_base_dir = output_target.parent
		output_prefix = output_target.stem
	else:
		output_base_dir = output_target
		output_prefix = input_csv.stem

	output_base_dir.mkdir(parents=True, exist_ok=True)

	if not input_csv.exists():
		raise FileNotFoundError(f"Input file not found: {input_csv}")

	df = load_and_prepare_csv(input_csv)
	time_col, true_col, pred_col = find_columns(df)

	for minutes in window_minutes:
		sec = minutes * 60
		agg_df, mape = aggregate_by_window(df, time_col, true_col, pred_col, sec)
		output_csv = output_base_dir / f"{output_prefix}_agg_{minutes}min.csv"
		agg_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

		print(f"[{minutes}min] Saved: {output_csv}")
		print(f"[{minutes}min] MAPE: {mape:.4f}%")


if __name__ == "__main__":
	main()
