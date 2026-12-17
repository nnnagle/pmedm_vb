"""Build a list of Minority-Serving Institutions (MSIs) with their 2025
Carnegie research designation (R1 / R2 / RCU) and public/private control.

Sources
-------
1. ED Office of Postsecondary Education, FY 2025 Eligibility Matrix (xlsx).
   ed.gov blocks scripted downloads, so this file must be downloaded by hand
   and passed with --matrix.
2. Carnegie Classifications, 2025 Research Activity Designation public data
   file (xlsx), passed with --carnegie. The site refuses Python's downloader,
   so fetch it by hand or with curl from CARNEGIE_URL below.
3. IPEDS HD2024 (institutional characteristics header file). Downloaded
   automatically unless --hd is given.

MSI rule
--------
Seven MSI types are used: AANAPISI, ANNH, HBCU, HSI, NASNTI, PBI, TCCU.
For AANAPISI, ANNH, HSI, NASNTI and PBI an institution counts only where the
sheet's "Meets the 2025 ... Definition" column is "Yes". The HBCU and TCCU
sheets have no such column; every institution listed on them counts.

Output
------
One row per institution that is an MSI of at least one type. Institutions
without a 2025 research designation are kept, with research_2025 = "None".

Usage
-----
python build_msi_list.py --matrix ope-2025-eligibility-matrix.xlsx \
    --carnegie 2025-RAD-Public-Data-File.xlsx --out msi_2025.csv
"""

import argparse
import io
import urllib.request
import zipfile

import pandas as pd

HD_URL = "https://nces.ed.gov/ipeds/datacenter/data/HD2024.zip"
# Source of the --carnegie file (for reference; not downloaded by this script).
CARNEGIE_URL = (
    "https://carnegieclassifications.acenet.edu/wp-content/uploads/"
    "2025/02/2025-RAD-Public-Data-File.xlsx"
)

# Sheets in the ED matrix that hold an MSI designation.
MSI_SHEETS = ["AANAPISI", "ANNH", "HBCU", "HSI", "NASNTI", "PBI", "TCCU"]

RESEARCH_LABELS = {
    "Research 1: Very High Spending and Doctorate Production": "R1",
    "Research 2: High Spending and Doctorate Production": "R2",
    "Research Colleges and Universities": "RCU",
}

# IPEDS CONTROL codes: 1 public, 2 private nonprofit, 3 private for-profit.
CONTROL_LABELS = {1: "Public", 2: "Private", 3: "Private"}


def clean(name):
    """Collapse whitespace/newlines in a column header."""
    return " ".join(str(name).split())


def read_msi_sheet(xlsx, sheet):
    """Return the UNITIDs that count as `sheet`-type MSIs."""
    raw = pd.read_excel(xlsx, sheet, header=None)
    # The header row position differs between sheets: find it by its first cell.
    header_row = raw.index[raw.iloc[:, 0].astype(str).str.strip() == "Institution Name"][0]
    df = raw.iloc[header_row + 1 :].copy()
    df.columns = [clean(c) for c in raw.iloc[header_row]]
    df = df.dropna(subset=["UnitID"])

    meets_cols = [c for c in df.columns if c.lower().startswith("meets the")]
    if meets_cols:  # AANAPISI, ANNH, HSI, NASNTI, PBI
        df = df[df[meets_cols[0]].astype(str).str.strip() == "Yes"]
    # HBCU and TCCU: every listed institution counts.

    return set(df["UnitID"].astype(int))


def load_hd(path):
    cols = ["UNITID", "INSTNM", "CITY", "STABBR", "CONTROL"]
    if path is None:
        with urllib.request.urlopen(HD_URL) as r:
            zf = zipfile.ZipFile(io.BytesIO(r.read()))
        csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        path = zf.open(csv_name)
    # utf-8-sig strips the byte-order mark that precedes "UNITID" in the file.
    return pd.read_csv(path, encoding="utf-8-sig", encoding_errors="replace", usecols=cols)


def load_carnegie(path):
    cc = pd.read_excel(path, sheet_name="Data")
    cc = cc[["UNITID", "2025 Research Activity Designation"]]
    cc["research_2025"] = cc["2025 Research Activity Designation"].map(RESEARCH_LABELS)
    unmapped = cc.loc[cc["research_2025"].isna(), "2025 Research Activity Designation"].unique()
    if len(unmapped):
        raise ValueError(f"Unrecognised Carnegie labels: {unmapped}")
    return cc[["UNITID", "research_2025"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix", required=True, help="ED FY2025 Eligibility Matrix .xlsx")
    ap.add_argument("--hd", help="IPEDS HD2024.csv (downloaded if omitted)")
    ap.add_argument("--carnegie", required=True, help="Carnegie 2025 RAD .xlsx")
    ap.add_argument("--out", default="msi_2025.csv")
    args = ap.parse_args()

    # 1. MSI flags: one boolean column per type.
    xlsx = pd.ExcelFile(args.matrix)
    msi_ids = {s: read_msi_sheet(xlsx, s) for s in MSI_SHEETS}
    all_ids = sorted(set().union(*msi_ids.values()))
    msi = pd.DataFrame({"UNITID": all_ids})
    for s in MSI_SHEETS:
        msi[s] = msi["UNITID"].isin(msi_ids[s])
    msi["msi_types"] = msi[MSI_SHEETS].apply(lambda r: ";".join(s for s in MSI_SHEETS if r[s]), axis=1)
    msi["n_msi_types"] = msi[MSI_SHEETS].sum(axis=1)

    # 2. Join IPEDS institution info.
    hd = load_hd(args.hd)
    out = msi.merge(hd, on="UNITID", how="left", indicator=True)
    missing = out.loc[out["_merge"] == "left_only", "UNITID"].tolist()
    if missing:
        print(f"WARNING: {len(missing)} MSI UNITIDs not found in IPEDS HD: {missing}")
    out = out.drop(columns="_merge")
    out["control"] = out["CONTROL"].map(CONTROL_LABELS)

    # 3. Join Carnegie research designation.
    out = out.merge(load_carnegie(args.carnegie), on="UNITID", how="left")
    out["research_2025"] = out["research_2025"].fillna("None")

    cols = ["UNITID", "INSTNM", "CITY", "STABBR", "control", "research_2025",
            "msi_types", "n_msi_types"] + MSI_SHEETS
    out = out[cols].sort_values(["research_2025", "control", "INSTNM"])
    out.to_csv(args.out, index=False)

    print(f"Wrote {len(out)} MSIs to {args.out}")
    print(pd.crosstab(out["research_2025"], out["control"], margins=True))


if __name__ == "__main__":
    main()
