"""Recreate HAF evaluation_v1 from the two original Zenodo ZIPs, no network."""
import argparse,csv,hashlib,shutil
from pathlib import Path
from zipfile import ZipFile

parser=argparse.ArgumentParser()
parser.add_argument("archive_dir",type=Path)
parser.add_argument("output_dir",type=Path)
a=parser.parse_args()
protocol=Path(__file__).resolve().parents[1]/"data/external_haf_protocol/0"
records=list(csv.DictReader((protocol/"manifest.csv").open(newline="",encoding="utf-8")))
assert len(records)==88
a.output_dir.mkdir(parents=True,exist_ok=False)
for archive in sorted({r["source_archive"] for r in records}):
    with ZipFile(a.archive_dir/archive) as z:
        for r in records:
            if r["source_archive"]!=archive: continue
            b=z.read(r["source_file"])
            assert hashlib.sha256(b).hexdigest()==r["sha256"],r["source_file"]
            dst=a.output_dir/r["path"]
            assert dst.resolve().is_relative_to(a.output_dir.resolve())
            dst.parent.mkdir(parents=True,exist_ok=True)
            dst.write_bytes(b)
for name in ["manifest.csv","pairs.csv"]:shutil.copyfile(protocol/name,a.output_dir/name)
print("Prepared and SHA-256 verified 88 HAF images.")
