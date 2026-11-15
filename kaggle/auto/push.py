"""Turns a request file from kaggle/queue/ into a Kaggle run. Called by the GitHub workflow.

Request file (JSON):
  {"job": "selfplay", "env": {"HOURS": "11"}, "gpu": false,
   "kernels": ["user/notebook-slug"], "datasets": ["user/dataset-slug"]}
Only "job" is required. "kernels" and "datasets" are data to attach as inputs.
Usage: push.py <request.json> [--dry-run]
"""
import json, os, re, subprocess, sys

path = sys.argv[1]
dry = "--dry-run" in sys.argv
req = json.load(open(path))
user = os.environ["KAGGLE_USERNAME"]
here = os.path.dirname(os.path.abspath(__file__))

job = req["job"]
if not re.fullmatch(r"[a-z0-9_]+", job) or not os.path.exists(os.path.join(here, "..", "jobs", job + ".sh")):
    sys.exit(f"unknown job: {job}")
stem = re.sub(r"[^a-z0-9]+", "-", os.path.splitext(os.path.basename(path))[0].lower()).strip("-")
slug = ("bastion-" + stem)[:50].strip("-")

full = lambda s: s if "/" in s else f"{user}/{s}"
meta = {
    "id": f"{user}/{slug}",
    "title": slug,
    "code_file": "main.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": bool(req.get("gpu", False)),
    "enable_internet": True,
    "dataset_sources": [f"{user}/bastion-keys"] + [full(d) for d in req.get("datasets", [])],
    "kernel_sources": [full(k) for k in req.get("kernels", [])],
    "competition_sources": [],
}
safe = {"job": job, "env": {str(k): str(v) for k, v in req.get("env", {}).items()}}
for k in safe["env"]:
    if "TOKEN" in k.upper() or "KEY" in k.upper() or "SECRET" in k.upper():
        sys.exit("request files must not contain tokens")

out = f"/tmp/kaggle-run/{slug}"
os.makedirs(out, exist_ok=True)
code = open(os.path.join(here, "kernel_main.py")).read().replace("__REQUEST__", json.dumps(safe))
open(f"{out}/main.py", "w").write(code)
json.dump(meta, open(f"{out}/kernel-metadata.json", "w"), indent=2)
print(f"run {meta['id']}: job {job}, gpu {meta['enable_gpu']}, "
      f"inputs {meta['dataset_sources'][1:] + meta['kernel_sources']}")
if dry:
    sys.exit(0)
r = subprocess.run(["kaggle", "kernels", "push", "-p", out], capture_output=True, text=True)
print(r.stdout.strip(), r.stderr.strip())
sys.exit(r.returncode)
