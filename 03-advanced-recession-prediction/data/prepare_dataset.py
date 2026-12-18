"""Build local monthly macroeconomic + NBER recession dataset from downloaded public sources.

Sources:
1. St. Louis Fed FRED-MD (McCracken & Ng): data/fred_md_current.csv
   https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/monthly/current.csv
2. NBER Business Cycle Dating Committee: data/nber_recessions.csv
   https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions
"""
from pathlib import Path
import re
from bs4 import BeautifulSoup
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent

SERIES_MAP = {
    "GS10": "gs10",
    "TB3MS": "tb3m",
    "FEDFUNDS": "fedfunds",
    "UNRATE": "unrate",
    "CPIAUCSL": "cpi",
    "INDPRO": "indpro",
    "PAYEMS": "payems",
    "BAA": "baa",
    "HOUST": "houst",
}


def parse_nber_html(html_path: Path) -> pd.DataFrame:
    soup = BeautifulSoup(html_path.read_text(encoding="utf-8"), "html.parser")
    cycles = []
    date_pat = re.compile(r"^([A-Za-z]+ \d{4})\s*\(")
    for tr in soup.find_all("tr"):
        cells = [td.get_text(strip=True) for td in tr.find_all(["th", "td"])]
        if len(cells) >= 3:
            m_peak = date_pat.match(cells[0])
            m_trough = date_pat.match(cells[1])
            if m_peak and m_trough:
                cycles.append({
                    "peak": pd.to_datetime(m_peak.group(1), format="%B %Y"),
                    "trough": pd.to_datetime(m_trough.group(1), format="%B %Y"),
                    "duration_months": int(cells[2]),
                })
    return pd.DataFrame(cycles)


def main() -> None:
    # 1. Load FRED-MD (row 0 is the transformation code row)
    fred_raw = pd.read_csv(DATA_DIR / "fred_md_current.csv")
    fred_raw = fred_raw[fred_raw["sasdate"] != "Transform:"].copy()
    fred_raw["date"] = pd.to_datetime(fred_raw["sasdate"])
    fred_raw = fred_raw.set_index("date").sort_index()

    macro = fred_raw[list(SERIES_MAP.keys())].rename(columns=SERIES_MAP)
    macro = macro.apply(pd.to_numeric, errors="coerce")
    macro = macro.loc["1959-01-01":]

    # Drop trailing empty rows if FRED-MD has any all-NaN rows at the end
    macro = macro.dropna(how="all")

    # 2. Parse NBER cycles and construct monthly USREC dummy
    # Standard NBER/FRED USREC convention: month after peak through trough (inclusive) = 1
    nber_html = DATA_DIR / "nber_page.html"
    nber_csv = DATA_DIR / "nber_recessions.csv"
    if nber_html.exists():
        cycles = parse_nber_html(nber_html)
        cycles.to_csv(nber_csv, index=False)
    else:
        cycles = pd.read_csv(nber_csv, parse_dates=["peak", "trough"])

    rec = pd.Series(0, index=macro.index, name="rec", dtype=int)
    for _, row in cycles.iterrows():
        start = row["peak"] + pd.DateOffset(months=1)
        end = row["trough"]
        rec.loc[(rec.index >= start) & (rec.index <= end)] = 1

    out = pd.concat([rec, macro], axis=1)
    out.index.name = "date"
    out_path = DATA_DIR / "us_macro_recession_dataset.csv"
    out.to_csv(out_path)
    print(f"Saved {out.shape[0]} rows x {out.shape[1]} cols to {out_path}")
    print(f"Date range: {out.index.min().date()} to {out.index.max().date()}")
    print("Missing values per column:\n", out.isna().sum())


if __name__ == "__main__":
    main()
