"""
ISM2411 Lab 14 — Clean a Messy Sales CSV
Author: Toghrul Guliyev
Run: python3 clean.py

SELF-ASSESSMENT
1. Filling feels the most ambiguous. Filling a missing unit_price with the
   mean is a guess: it keeps the row, but the price may be wrong for that
   product. Before doing this on real data I would want to know why the
   value is missing (system error, free item, not entered yet) and whether
   I could look up the real price by product_category or order_id.

2. Yes. Every cleaning step has a comment that says why, not just what:
   why rows without order_id/order_date are dropped (they can't be traced
   or placed in time), why 9999 quantities are dropped (a typed
   placeholder, not a real order), and why negative revenues are kept
   (they are returns, real money paid back).

3. The negative revenues. I expected every sale to be positive, but some
   rows are returns. Removing them would overstate total revenue, so they
   have to stay in the data.
"""

import pandas as pd

# ---------------------------------------------------------------
# Exercise 1 — Inspect
# ---------------------------------------------------------------
df = pd.read_csv("data/messy_sales.csv")
print("=== Exercise 1: Inspect ===")
df.info()
print(df.isnull().sum())
print("Percent missing per column:")
print((df.isnull().mean() * 100).round(1))
print("Duplicate rows:", df.duplicated().sum())

# Data quality issues observed:
# 1. "Unit Price" is dtype object (str), but it should be float. It holds
#    text like "$1,299.00", so the "$" and "," must be stripped first.
# 2. "Order Date" is dtype object (str), not datetime. Dates are typed in
#    more than one format, and some cells hold junk like "TBD".
# 3. "Quantity Sold" is float64 but should be int64: it has missing values,
#    and NaN forces pandas to store the column as float.
# 4. Missing values: "Region" is about 2% missing (108 rows) and
#    "Customer ID" about 7% missing. 56 rows (1.2% of 4,800) are missing
#    "Order ID" or "Order Date".
# 5. 48 rows (1.0% of 4,800) are exact duplicates.
# 6. Column names are inconsistent (capital letters and spaces).

# ---------------------------------------------------------------
# Exercise 2 — Standardize column names
# ---------------------------------------------------------------
print("\n=== Exercise 2: Standardize column names ===")
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
print(df.columns.tolist())

# ---------------------------------------------------------------
# Exercise 3 — Handle missing values
# ---------------------------------------------------------------
print("\n=== Exercise 3: Handle missing values ===")
print("Shape before:", df.shape)

# Drop rows missing order_id or order_date: without an ID the order can't
# be traced, and without a date it can't be placed in time. Guessing
# these would create fake records.
df = df.dropna(subset=["order_id", "order_date"])

# Fill numeric columns that have only a few gaps with the column mean.
# Dropping those rows would throw away otherwise good orders, and the
# mean barely changes the totals when only a few values are missing.
for col in df.select_dtypes(include="number").columns:
    if col not in ("order_id", "customer_id"):
        df[col] = df[col].fillna(df[col].mean())

print("Shape after:", df.shape)
print(df.isnull().sum())

# ---------------------------------------------------------------
# Exercise 4 — Fix types
# ---------------------------------------------------------------
print("\n=== Exercise 4: Fix types ===")
# Dates typed another way (e.g. 03/14/2025) and junk like "TBD" become NaT.
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
print("Dates that became NaT:", df["order_date"].isna().sum())
# A row without a valid date can't be placed in time, same reason as Ex 3.
df = df.dropna(subset=["order_date"])

# "$1,299.00" -> 1299.0 and "-$45.00" -> -45.0
df["unit_price"] = (
    df["unit_price"].astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
    .replace({"nan": None, "": None})
    .astype(float)
)
# Fill the few prices that were blank with the mean (same reason as Ex 3).
df["unit_price"] = df["unit_price"].fillna(df["unit_price"].mean())

# quantity_sold must have no gaps before it can be an int.
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].mean())
df["quantity_sold"] = df["quantity_sold"].round().astype(int)

df["revenue"] = (df["unit_price"] * df["quantity_sold"]).round(2)
print(df.dtypes)

# ---------------------------------------------------------------
# Exercise 5 — Check duplicates
# ---------------------------------------------------------------
print("\n=== Exercise 5: Check duplicates ===")
print("Duplicate rows:", df.duplicated().sum())
# Duplicates are the same order entered twice; keeping them would
# double-count revenue.
df = df.drop_duplicates()
print("Shape after dropping duplicates:", df.shape)

# ---------------------------------------------------------------
# Exercise 6 — Describe
# ---------------------------------------------------------------
print("\n=== Exercise 6: Describe ===")
print(df.describe())

# Suspicious statistics:
# 1. revenue has a negative min. Business explanation: these are returns
#    or refunds, real money that went back to customers. KEEP them,
#    otherwise total revenue would be overstated.
# 2. quantity_sold has a max of 9,999, far above the mean and median.
#    Business explanation: a placeholder someone typed, not a real order.
#    It inflates the mean and revenue, so DROP those rows.
print("Rows with quantity_sold == 9999:", (df["quantity_sold"] == 9999).sum())
df = df[df["quantity_sold"] != 9999]
print("Shape after dropping 9999 placeholders:", df.shape)

# ---------------------------------------------------------------
# Exercise 7 — Save
# ---------------------------------------------------------------
print("\n=== Exercise 7: Save ===")
df.to_csv("data/clean_sales.csv", index=False)

check = pd.read_csv("data/clean_sales.csv")
check.info()  # order_date comes back as text: a CSV has no date type

check = pd.read_csv("data/clean_sales.csv", parse_dates=["order_date"])
check.info()  # now order_date is datetime64
print("Final shape:", check.shape)