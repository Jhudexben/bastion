# Running Bastion jobs on Kaggle from a phone

## One-time setup

1. Create a Kaggle account and verify your phone number (Settings). This unlocks
   internet access and GPUs in notebooks.
2. On GitHub: Settings, Developer settings, Personal access tokens, Fine-grained
   tokens, Generate new token. Repository access: only `bastion`. Permissions:
   Contents, Read and write. Copy the token.
3. On Kaggle: New Notebook. In the notebook menu open Add-ons, Secrets, add a
   secret named `GITHUB_TOKEN`, paste the token, and attach it to the notebook.
4. In the notebook's settings turn Internet on.

## Running a job

Paste this as the notebook's only cell. Change `JOB` to the job you want.

```python
import os, subprocess
from kaggle_secrets import UserSecretsClient

os.environ["GH_TOKEN"] = UserSecretsClient().get_secret("GITHUB_TOKEN")
os.environ["JOB"] = "baseline"

script = r'''
set -e
git config --global credential.helper '!f() { echo "username=x-access-token"; echo "password=$GH_TOKEN"; }; f'
rm -rf /tmp/bastion
git clone -q --depth 1 https://github.com/Jhudexben/bastion /tmp/bastion
bash /tmp/bastion/kaggle/run.sh "$JOB"
'''
subprocess.run(["bash", "-c", script], check=True)
```

Then choose Save Version, Save and Run All (Commit). The job runs in the
background for up to 12 hours and the phone can be closed.

## Where results go

Each job writes a folder `results/<job>-<date>/` and pushes it to the `results`
branch of the repository. A copy is kept in the notebook's output in case the
push fails.

## Jobs

| Job | Hardware | What it does | Rough duration |
|---|---|---|---|
| `baseline` | CPU | Records the machine, builds Bastion, plays 200 games each against four anchor engines | 3 hours |
