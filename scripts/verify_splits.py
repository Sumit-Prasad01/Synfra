"""Usage: python verify_splits.py train val test   (parquet or csv)"""
import sys
import pandas as pd


def check(tr, va, te):
    errors = []
    if not tr.TransactionDT.max() < va.TransactionDT.min():
        errors.append("train overlaps val in time")
    if not va.TransactionDT.max() < te.TransactionDT.min():
        errors.append("val overlaps test in time")
    if not (list(tr.columns) == list(va.columns) == list(te.columns)):
        errors.append("columns differ between splits")
    n = len(set(tr.columns) - {"TransactionID", "TransactionDT", "isFraud"})
    if not 30 <= n <= 50:
        errors.append(f"{n} features, expected 30-50")
    for name, d in (("train", tr), ("val", va), ("test", te)):
        print(f"{name}: rows={len(d)} fraud={d.isFraud.mean():.4f}")
    return errors


if __name__ == "__main__":
    read = lambda p: pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)
    errs = check(*(read(p) for p in sys.argv[1:4]))
    print("\n".join(errs) or "OK")
    sys.exit(bool(errs))
