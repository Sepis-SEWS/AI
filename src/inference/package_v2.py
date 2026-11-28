"""Package the frozen v2 research inference files without patient data."""
from __future__ import annotations
import importlib.metadata as md
import json
from pathlib import Path
import zipfile
from predict_v2 import ROOT, MODEL_FILE, POLICY_FILE, CALIBRATOR_FILE, load_frozen_model, self_test, file_sha256

def main():
    model, stats = load_frozen_model()
    self_test(model, stats)
    # Include Python source dependencies used by the unchanged feature constructor.
    paths = [ROOT / p for p in (MODEL_FILE, POLICY_FILE, CALIBRATOR_FILE, "README.md", "requirements.txt")]
    for folder in ("src/inference", "src/preprocessing", "src/training"):
        paths.extend(sorted((ROOT / folder).glob("*.py")))
    packages = ("numpy", "pandas", "scikit-learn", "xgboost", "joblib", "torch", "matplotlib")
    versions = "".join(f"{p}=={md.version(p)}\n" for p in packages)
    inventory = {str(p.relative_to(ROOT)).replace("\\", "/"): file_sha256(p) for p in paths}
    out = ROOT / "dist" / "sews-v2-16-inference.zip"
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        raise FileExistsError(f"Preserving existing package: {out}")
    tmp = out.with_suffix(".tmp")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for p in paths:
                z.write(p, p.relative_to(ROOT).as_posix())
            z.writestr("requirements-inference-lock.txt", versions)
            z.writestr("package-inventory.json", json.dumps(inventory, indent=2))
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise ValueError("ZIP integrity failure")
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    print(json.dumps({"status":"PASS","package":str(out),"sha256":file_sha256(out),"bytes":out.stat().st_size,"test_patients_evaluated":0},indent=2))

if __name__ == "__main__":
    main()
