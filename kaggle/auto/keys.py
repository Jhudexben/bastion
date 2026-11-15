"""Keeps a private Kaggle dataset ("bastion-keys") holding the tokens that runs need.
Runs started through the API cannot use Kaggle's per-notebook Secrets, so the tokens are
passed this way. The dataset is private to the account. Called by the GitHub workflow."""
import json, os, subprocess, sys, time

user = os.environ["KAGGLE_USERNAME"]
tokens = {"GITHUB_TOKEN": os.environ.get("RUN_GH_TOKEN", ""), "LICHESS_TOKEN": os.environ.get("LICHESS_TOKEN", "")}
if not tokens["GITHUB_TOKEN"]:
    sys.exit("RUN_GH_TOKEN secret is not set in the repository")
d = "/tmp/bastion-keys"
os.makedirs(d, exist_ok=True)
json.dump(tokens, open(f"{d}/bastion_keys.json", "w"))
json.dump({"title": "bastion-keys", "id": f"{user}/bastion-keys", "licenses": [{"name": "CC0-1.0"}]},
          open(f"{d}/dataset-metadata.json", "w"))
exists = subprocess.run(["kaggle", "datasets", "status", f"{user}/bastion-keys"], capture_output=True, text=True)
if exists.returncode != 0 or "ready" not in exists.stdout.lower():
    r = subprocess.run(["kaggle", "datasets", "create", "-p", d], capture_output=True, text=True)
    print("keys dataset created:", r.returncode == 0, (r.stdout + r.stderr).strip()[-300:].replace(tokens["GITHUB_TOKEN"], "***"))
    if r.returncode != 0:
        sys.exit(1)
    time.sleep(60)      # give Kaggle time to make it attachable
elif os.environ.get("REFRESH_KEYS") == "1":
    r = subprocess.run(["kaggle", "datasets", "version", "-p", d, "-m", "update"], capture_output=True, text=True)
    print("keys dataset updated:", r.returncode == 0)
    time.sleep(60)
else:
    print("keys dataset present")
