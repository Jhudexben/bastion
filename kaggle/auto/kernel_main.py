"""Runs on Kaggle. Started by the GitHub workflow (kaggle/auto/push.py), not by hand.
The request below is filled in when the run is created. It never contains a token."""
import glob, json, os, subprocess

REQUEST = json.loads(r'''__REQUEST__''')

keys = {}
for f in glob.glob("/kaggle/input/**/bastion_keys.json", recursive=True):
    keys = json.load(open(f))


def secret(name):
    try:
        from kaggle_secrets import UserSecretsClient
        v = UserSecretsClient().get_secret(name)
        if v:
            return v
    except Exception:
        pass
    return keys.get(name, "")


os.environ["GH_TOKEN"] = secret("GITHUB_TOKEN")
if not os.environ["GH_TOKEN"]:
    raise SystemExit("no GitHub token available to this run")
lichess = secret("LICHESS_TOKEN")
if lichess:
    os.environ["LICHESS_TOKEN"] = lichess
os.environ["JOB"] = REQUEST["job"]
for k, v in REQUEST.get("env", {}).items():
    os.environ[k] = str(v)
print("job:", REQUEST["job"], "settings:", REQUEST.get("env", {}), flush=True)

script = r'''
set -e
git config --global credential.helper '!f() { echo "username=x-access-token"; echo "password=$GH_TOKEN"; }; f'
rm -rf /tmp/bastion
git clone -q --depth 1 https://github.com/Jhudexben/bastion /tmp/bastion
bash /tmp/bastion/kaggle/run.sh "$JOB"
'''
subprocess.run(["bash", "-c", script], check=True)
