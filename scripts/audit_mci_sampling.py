"""Audit the archived MCI sampling artifacts and write a JSON receipt."""
import argparse
import json
from pathlib import Path

from kiri.mci_sampling_audit import audit_mci_sampling


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acc", required=True)
    parser.add_argument("--start-year", type=int, default=2011)
    parser.add_argument("--end-year", type=int, default=2020)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = audit_mci_sampling(args.acc, args.start_year, args.end_year)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "source_period": result["source_period"],
                      "total": result["total"], "output": str(path)}, allow_nan=False))


if __name__ == "__main__":
    main()
