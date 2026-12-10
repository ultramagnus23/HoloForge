# Portable runner

Run the Part 2 simulations on any machine from one folder you can carry on a
drive. Nothing is installed system-wide: the environment, logs and packed
results all live inside the repository folder.

## Get it

- **Windows:** download `HoloForge-portable-windows-x64` from the latest
  "Build portable runner" run under the repository's Actions tab, unzip it,
  and double-click `HoloForgeRunner.exe`.
- **Linux or anywhere with Python 3.9+:** `python runner/holorun.py`

## On a new machine (makerspace GPU box)

1. Option 1, **Set up**: detects the NVIDIA driver, downloads Python 3.11 and
   the matching CUDA build of PyTorch into `.holoenv/` (a few GB, one time per
   machine, needs internet).
2. Option 2, **Doctor**: confirms torch sees every GPU and runs the fast tests.
3. Option 3, **Probe**: times one job per method and estimates campaign hours.
4. Option 4, **Run GPU campaign**: starts 4 workers per GPU across every GPU
   and shows progress each minute. Ctrl+C is safe; rerunning resumes and skips
   finished jobs.
5. Option 8, **Pack**: writes `out/holoforge_results_<host>_<time>.zip`. Unzip
   it over your repo at home; result files are one per job, so nothing is
   overwritten.

Command line equivalents:

```bash
python runner/holorun.py setup
python runner/holorun.py doctor
python runner/holorun.py probe --manifest M1A
python runner/holorun.py campaign --queue P1,M1A --hours 20 --gpus 0,1
python runner/holorun.py pack
```

## No internet at the makerspace

On a machine with internet and the same OS, download the wheels once and copy
the folder with the repo:

```bash
pip download torch --index-url https://download.pytorch.org/whl/cu126 -d runner/wheels
pip download -r part2/code/requirements.txt -d runner/wheels
```

`setup` installs from `runner/wheels/` when it is present. Pick the CUDA tag
(`cu126` above) that the makerspace driver supports; `doctor` prints it.
