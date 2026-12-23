# Singularity image

[domyn-eval.def](domyn-eval.def) builds an image of domyn-eval meant to run without internet access:

- domyn-eval, with the `inspect-ai` and `lm-eval` extras, and domyn-swarm in `/opt/venv`, on `PATH`;
- the suites in `/opt/domyn-eval/suites`, each with the `.venv` that `domyn-eval run` would install, and
  `SUITES_BASE_DIR` pointing there;
- `uv` set to run offline, so the suites' `uv sync` only checks the installed environments.

## Build

From the root of a checkout with the suites:

```sh
git clone --recurse-submodules https://github.com/DomynAI/domyn-eval.git
cd domyn-eval
singularity build --notest domyn-eval.sif singularity/domyn-eval.def
```

Only what the install and the runs need is copied: `pyproject.toml`, `uv.lock`, `README.md`, `LICENSE`, `src/`,
`configs/` and `suites/`. The suites are copied whole, then cleaned of what is local to their checkouts (`.env`,
`.venv`, `runs/`, the tool caches and `__pycache__`), so a working checkout builds the same image as a fresh clone.

- `--bind <dir>:/uv-cache` keeps uv's downloads between builds.
- `--build-arg SWARM_REV=<commit>` installs that domyn-swarm over the one `uv.lock` pins; `SWARM_REV=` keeps the
  locked one. The default is set in the `.def`.

## Test

Without network, as on the cluster: the suites' `uv sync` must find everything installed.

```sh
singularity test --writable-tmpfs domyn-eval.sif
```

`--writable-tmpfs`, here and when running: `uv sync` may write its lock file into the read-only environments.

## Run

The datasets are not in the image. Fill the caches with `domyn-eval prefetch` where there is internet (see the
[README](../README.md)), copy them over, and run with `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1`:

```sh
singularity exec --writable-tmpfs domyn-eval.sif domyn-eval run config.toml --recipe math --no-setup
```

`--no-setup` skips the suites' setup: in the image the environments are installed and the caches were filled outside,
while the setup's prefetch turns the Hugging Face offline flags off and retries the hub before each cached file, which
can take tens of seconds per entry without internet. A dataset missing from the caches then fails when its task runs,
not during setup.

`--recipe` reads `general.recipes_file`, which defaults to `configs/recipes.toml` relative to the working directory:
unless you run from a clone of this repository, that file is not there. Point it at the recipes in the image, in
`config.toml`:

```toml
[general]
recipes_file = "/opt/domyn-eval/configs/recipes.toml"
```

`--sbatch` and `--on-replica` do not work from the image yet; they will be available soon. Both start the suite's
command on a compute node by its path in the image, but the job or the `srun` step runs outside the image, where that
path does not exist.

In the image, run `uv sync --inexact` only, as domyn-eval does: a plain `uv sync` uninstalls a suite's own package
(bfcl), which the image keeps as built.

A project with its own suites or task packages can build on this image (`Bootstrap: localimage`) and install them
with `uv pip install --no-deps`. For inspect's `task_packages`, set `INSPECT_SKIP_TASK_PACKAGES_INSTALL=1` in the
image, so the setup does not install them again.
