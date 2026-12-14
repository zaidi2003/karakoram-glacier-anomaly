import pandas as pd
import shutil

file = "era5_monthly.csv"

# Keep an untouched copy
shutil.copy2(file, "era5_monthly_backup.csv")

monthly = pd.read_csv(file)
monthly["date"] = pd.to_datetime(monthly["date"])
monthly["month"] = monthly["date"].dt.to_period("M")

# Merge complementary rows, taking the first non-null value per column
merged = (
    monthly.sort_values("date")
    .groupby(["box", "month"], as_index=False)
    .first()
)

# Restore date as the first day of each month
merged["date"] = merged["month"].dt.to_timestamp()
merged = merged.drop(columns="month")

# Put columns back in their original order
merged = merged[monthly.columns.drop("month")]

# Save merged data
merged.to_csv(file, index=False)

print("Original rows:", len(monthly))
print("Merged rows:", len(merged))
print("Records per box:", merged.groupby("box").size().unique())
print("\nMissing values:")
print(merged.isna().sum())
print("\nSaved:", file)
print("Backup: era5_monthly_backup.csv")