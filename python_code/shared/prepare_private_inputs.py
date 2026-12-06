"""Read the authorized clinical workbook and export the inputs used by the figure scripts."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from openpyxl import load_workbook


# Keep the original sheet and row order. A row ID identifies an interaction record.
DATASETS = ("K08", "D14", None, "ASPD_investor_extra", "K10", "unresolved_32")


def amount(value):
    """Preserve integer-valued transfers exactly when reproducing the trajectory hash."""
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("A recorded transfer is missing or non-finite.")
    return int(x) if x.is_integer() else x


def records_from_workbook(path):
    """Yield behavioral records under the original workbook's role and diagnosis labels."""
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        for s, dataset in enumerate(DATASETS, 1):
            sheet = f"sheet{s}"
            rows = iter(book[sheet].values)
            names = next(rows)
            for index, values in enumerate(rows, 2):
                if values[0] is None:
                    continue
                row = dict(zip(names[:27], values[:27]))
                i = [amount(row[f"I{t}"]) for t in range(1, 11)]
                r = [amount(row[f"T{t}"]) for t in range(1, 11)]
                if any(iv < 0 or iv > 20 or rv < 0 or rv > 3 * iv for iv, rv in zip(i, r)):
                    raise ValueError(f"Invalid transfer in {sheet}, row {index}")
                # Sheet 3 contains the impersonal and personal human-partner settings.
                context = row["TRUTYPE"].strip()
                study = ("K05" if context == "IMPERS" else "T06") if s == 3 else dataset
                role = "investor" if s in (2, 4) else ("both" if s == 3 else "trustee")
                group = row["INVDIAG" if role == "investor" else "TRUDIAG"].strip()
                signature = json.dumps([i, r], separators=(",", ":")).encode()
                yield dict(
                    id=f"{sheet}_{index}",
                    group=group,
                    dataset=study,
                    human_role=role,
                    context=context,
                    endowment=20,
                    multiplier=3,
                    n_rounds=10,
                    investments=i,
                    returns=r,
                    investment_status="observed",
                    return_status="observed",
                    source_sheet=sheet,
                    source_excel_row=index,
                    trajectory_sha256=hashlib.sha256(signature).hexdigest(),
                )
    finally:
        book.close()


def main():
    """Write an external clinical input file; keep it outside the distributable code directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workbook", required=True, type=Path, help="Authorized six-sheet clinical workbook (data.xlsx)."
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="A new JSON file in your private data directory."
    )
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Choose an output path outside the code package for the private behavioral records.")
    rows = list(records_from_workbook(args.workbook))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    print(f"Exported {len(rows)} interactions to {args.output}.")


if __name__ == "__main__":
    main()
