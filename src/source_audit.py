from __future__ import annotations
import csv
from pathlib import Path
import duckdb
import pandas as pd

EXPECTED_COLUMNS = (
    "countryiso3", "date", "admin1", "admin2", "market", "market_id",
    "latitude", "longitude", "category", "commodity", "commodity_id",
    "unit", "priceflag", "pricetype", "currency", "price", "usdprice",
)


def find_raw_dir(root: Path | None = None) -> Path:
    base = (root or Path.cwd()).resolve()
    for cand in [base / "data" / "raw", base.parent / "archive (1)", base / "archive (1)"]:
        if cand.exists() and list(cand.glob("wfp_food_prices_global_*.csv")):
            return cand
    raise FileNotFoundError("Could not locate wfp_food_prices_global_*.csv files.")


def verify_annual_csvs(raw_dir: Path) -> pd.DataFrame:
    files = sorted(raw_dir.glob("wfp_food_prices_global_*.csv"))
    assert len(files) == 12, f"Expected 12 annual CSVs, got {len(files)}"
    rows = []
    for f in files:
        with open(f, "r", encoding="utf-8-sig", newline="") as fh:
            header = tuple(next(csv.reader(fh)))
        assert header == EXPECTED_COLUMNS, f"Schema mismatch in {f.name}"
        rows.append({"file": f.name, "size_mb": round(f.stat().st_size / (1024 * 1024), 2), "columns": len(header)})
    return pd.DataFrame(rows)


def audit_with_duckdb(raw_dir: Path) -> dict:
    glob_path = (raw_dir / "wfp_food_prices_global_*.csv").as_posix()
    con = duckdb.connect(":memory:")
    con.execute(f"CREATE VIEW raw_v AS SELECT * FROM read_csv('{glob_path}', header=true, auto_detect=true)")
    summary = con.execute("""
        SELECT count(*) AS total_rows, min(date) AS min_date, max(date) AS max_date,
               count(DISTINCT countryiso3) AS n_countries, count(DISTINCT market_id) AS n_markets,
               count(DISTINCT commodity_id) AS n_commodities
        FROM raw_v
    """).fetchdf()
    multi_curr = con.execute("""
        SELECT countryiso3, currency, count(*) AS n_rows
        FROM raw_v
        WHERE countryiso3 IN (SELECT countryiso3 FROM raw_v GROUP BY 1 HAVING count(DISTINCT currency) > 1)
        GROUP BY 1, 2 ORDER BY 1, 3 DESC
    """).fetchdf()
    tail_2026 = con.execute("""
        SELECT strftime(date, '%Y-%m') AS ym, priceflag, count(*) AS n_rows, count(DISTINCT countryiso3) AS n_countries
        FROM raw_v WHERE date >= DATE '2026-01-01' GROUP BY 1, 2 ORDER BY 1, 2
    """).fetchdf()
    con.close()
    return {"summary": summary, "multi_currency": multi_curr, "tail_2026": tail_2026}
