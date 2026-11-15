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
| `baseline` | CPU | Records the machine, builds Bastion, plays 200 games each against four anchor engines | 2 hours |
| `leela_probe` | CPU | Downloads a small sample of Leela data, converts it, checks the conversion against Bastion, reports speed | 15 minutes |
| `leela_convert` | CPU | Converts Leela data in bulk with four parallel downloads, keeps quiet legal positions, stops at 17 GB or 10.5 hours. Data files stay in the notebook output under `data/` | up to 10.5 hours |
| `selfplay` | CPU | Self-play data on every core for 11 hours. Data files stay in the notebook output under `data/` | 11 hours |

## Keep data jobs in separate notebooks

Each notebook version has its own output. Run `selfplay` in one notebook and
`leela_convert` in another, so neither replaces the other's data and a later
training notebook can attach both outputs as inputs.

## Network lineages

Two families of networks are trained and compared:

- `self`: trained only on Bastion's own self-play data.
- `mix`: trained on Leela's open data first, then fine-tuned on self-play.

Leela's training data is released under the Open Database License (ODbL 1.0).
Any network trained on it must say so.

## Lichess bot job

Runs Bastion on Lichess for one session (about 11 hours), playing rated blitz and rapid
against other bots and anyone who challenges it. No opening book and no online help,
so the rating is the engine's own.

One-time setup:

1. Create a new Lichess account for the bot. It must never have played a game.
2. On Lichess: Preferences, API access tokens, new token, tick only "Play games with the bot API".
3. In the Kaggle notebook: Add-ons, Secrets, add `LICHESS_TOKEN` with that token and attach it.

Cell (same as the usual one, plus the Lichess token line):

```python
import os, subprocess
from kaggle_secrets import UserSecretsClient
os.environ["GH_TOKEN"] = UserSecretsClient().get_secret("GITHUB_TOKEN")
os.environ["LICHESS_TOKEN"] = UserSecretsClient().get_secret("LICHESS_TOKEN")
os.environ["JOB"] = "lichess"
script = r'''
set -e
git config --global credential.helper '!f() { echo "username=x-access-token"; echo "password=$GH_TOKEN"; }; f'
rm -rf /tmp/bastion
git clone -q --depth 1 https://github.com/Jhudexben/bastion /tmp/bastion
bash /tmp/bastion/kaggle/run.sh "$JOB"
'''
subprocess.run(["bash", "-c", script], check=True)
```

The first run switches the account to a bot account, which cannot be undone.

## Training job (GPU)

Trains three networks: `self` (self-play only), `leela` (Leela only) and `mix` (leela, then
fine-tuned on self-play). Needs a notebook with the GPU switched on and the data notebooks
attached as inputs. Uses about 6.5 hours of the weekly GPU allowance with the default settings.

1. New notebook. Settings: Accelerator = GPU T4 x2, Internet on.
2. Add Input, choose Notebooks, Your Work, and add the Leela notebook and each self-play notebook.
3. Add-ons, Secrets: switch on `GITHUB_TOKEN`.
4. Usual cell with `"JOB"` set to `"train"`, then Save Version, Save & Run All.

The job first checks the trainer against the engine on real records and refuses to train if
they disagree. Networks are pushed to the `results` branch under `train-<stamp>/nets`.

## Network test job (CPU)

`"JOB"` = `"net_test"` plays every network from the latest training run against the current
one (160 games each) and writes a table. No GPU needed.

## Tournament mode (Lichess job)

Add one line to the Lichess cell before starting it:

```python
os.environ["TOURNAMENT"] = "https://lichess.org/tournament/XXXXXXXX"   # arena
# or
os.environ["SWISS"] = "https://lichess.org/swiss/XXXXXXXX"             # swiss
```

Optional: `os.environ["TEAM"] = "team-id"` for team events, `os.environ["TPASSWORD"] = "code"`
for an entry code, `os.environ["HOURS"] = "3"` to stop after the event. In this mode the bot
sends no challenges, declines outside challenges and plays one game at a time.

## Automatic runs

A new file in `kaggle/queue/` starts a Kaggle run through the GitHub workflow in
`.github/workflows/kaggle.yml`. One-time setup, in the repository's Settings, Secrets and
variables, Actions: `KAGGLE_USERNAME`, `KAGGLE_KEY` (or `KAGGLE_API_TOKEN`), `RUN_GH_TOKEN`
(the same fine-grained GitHub token the notebooks use) and, for the bot, `LICHESS_TOKEN`.
The workflow copies the two run tokens into a private Kaggle dataset called `bastion-keys`,
because runs started through the API cannot read per-notebook Kaggle Secrets.
