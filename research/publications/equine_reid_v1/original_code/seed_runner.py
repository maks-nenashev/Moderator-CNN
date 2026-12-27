"""Run from ~/Moderator-CNN inside the existing venv. No downloads."""
from pathlib import Path
import hashlib, subprocess, sys, json, datetime, zipfile, csv

source = Path("research/equine_v5/train_metric_head.py")
expected = "d3df240e351393402be1dd8632a25fe7442b07bef120000e48ea20cc32f80049"
assert hashlib.sha256(source.read_bytes()).hexdigest() == expected, "Original training source changed"
original = source.read_text()
seeds = [42, 7, 17, 73, 101]
root = Path("runs/equine_v6")
outputs = []
for seed in seeds:
    out = root / f"seed_{seed}"
    assert not out.exists(), f"Already exists: {out}; preserve earlier run and inspect."
    code = original.replace("SEED = 42", f"SEED = {seed}").replace(
        'OUTPUT = Path("runs/equine_v5/metric_v1")', f'OUTPUT = Path("{out.as_posix()}")')
    assert code != original and f'OUTPUT = Path("{out.as_posix()}")' in code
    # Keep the original data split, hyperparameters, selection and evaluation code.
    print(f"\n===== V6 SEED {seed} =====", flush=True)
    subprocess.run([sys.executable, "-u", "-c", code], check=True)
    m = json.loads((out / "metrics.json").read_text())
    assert m["config"]["seed"] == seed
    outputs.append(out)

haf = Path.home() / "Downloads/equine_datasets/haf2024/evaluation_v1"
examples = [
    "query/02/video20_pain_0001.png",
    "gallery/03/video04_nopain_0514.png",
    "gallery/02/video03_nopain_0001.png",
    "query/01/video05_pain_0251.png",
    "gallery/03/video04_nopain_0771.png",
    "gallery/01/video02_nopain_0066.png",
]
target = Path.home() / "MVA_research_audit"
target.mkdir(exist_ok=True)
archive = target / ("MVA_equine_V6_P2_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".zip")
with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
    for out in outputs:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, p.as_posix())
    z.write(source, source.as_posix())
    for name in ("manifest.csv", "pairs.csv"):
        z.write(haf/name, "haf_protocol/"+name)
    with (haf/"manifest.csv").open(newline="") as f:
        hashes = {r["path"]:r["sha256"] for r in csv.DictReader(f)}
    for rel in examples:
        p = haf/rel
        if not p.is_file():
            print("MISSING EXAMPLE:", p)
            continue
        assert hashlib.sha256(p.read_bytes()).hexdigest() == hashes[rel], f"Image mismatch: {rel}"
        z.write(p, "haf_examples/"+rel)
print("ARCHIVE:", archive)
print("SHA256:", hashlib.sha256(archive.read_bytes()).hexdigest())
