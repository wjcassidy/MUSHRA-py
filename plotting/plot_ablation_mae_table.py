"""Save tables (CSV) of the mean absolute error, relative to the target room, of the EDT (mid), C80 (mid),
DSE curvature and colouration of the ablation runs' test RIRs and the passive rooms.

The ablation runs are read from ABLATION_DIR, which holds one folder per passive/target combination (e.g.
R2T2), each holding one folder per run named <ablation>_Seed<n> (e.g. FullOptim_Seed0). Each RIR is compared
with the target room RIR at the same source/receiver position, and the absolute errors are averaged over the
positions of each position group (POSITION_GROUPS), giving one MAE per run.

Two tables are saved:
  - OUTPUT_PATH: only the MAIN_SEED runs of the conditions run in every combination (and the passive room),
    each cell the mean MAE over all the combinations
  - SEEDS_OUTPUT_PATH: only SEEDS_COMBINATION, each cell the mean MAE over its seeds +/- their sample standard
    deviation (the passive room has no seeds, so its row has no standard deviation)

Metrics (W channel only):
  - EDT and C80: as plot_edt_c80_tables.py, the mean of the 500 Hz and 1 kHz bands (ISO 3382-1 EDT_M, C80_M)
  - Curvature: the unpleasantness model's DSE.getCurvature
  - Colouration: the unpleasantness model's Colouration.getColouration

Usage:
    python plotting/plot_ablation_mae_table.py [--output PATH] [--seeds-output PATH]
"""

import argparse
import csv
import multiprocessing
import re
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common import REPO_ROOT, combination_sort_key
from plot_edt_c80_tables import clarity, early_decay_time
from plot_strength import direct_sound, octave_bandpass, read_w_channel
from plot_unpleasantness import DATASET_ROOT, select_positions
import Colouration
import DSE

# Settings
ABLATION_DIR = DATASET_ROOT / "Ablation Results"
OUTPUT_PATH = REPO_ROOT / "tables" / "ablation_mae.csv"
SEEDS_OUTPUT_PATH = REPO_ROOT / "tables" / "ablation_mae_R2T2_seeds.csv"
MAIN_SEED = 0                                 # The only seed used in the main (cross-combination) table
SEEDS_COMBINATION = "R2T2"                    # The combination whose seeds are compared in the seeds table
PASSIVE_LABEL = "Passive"
POSITION_GROUPS = {                           # Row blocks: plot_unpleasantness.py POSITIONS mode: label
    "central": "Main positions",
    "stress_receivers": "Off-centre receivers",
    "stress_sources": "Audience sources",
}
# Row order of the ablations (folder name prefixes); any others found are appended alphabetically
ABLATION_ORDER = ["FullOptim", "GEQEnvFOA", "FIRNoEnvFOA", "GEQNoEnvFOA", "FIREnvOmni", "FIREnvFOANoSpectral"]
MID_BANDS = [500, 1000]                       # Averaged for EDT_M and C80_M
MAX_WORKERS = None                            # Processes used (None: one per CPU)

METRICS = {
    # key: (CSV column heading, decimals)
    "edt": ("EDT (mid) (s)", 3),
    "c80": ("C80 (mid) (dB)", 2),
    "curvature": ("Curvature", 3),
    "colouration": ("Colouration", 3),
}

RUN_RE = re.compile(r"^(.+)_Seed(\d+)$")


def dataset_dirs(combination):
    room, target = re.fullmatch(r"R(\d+)T(\d+)", combination).groups()
    dataset = DATASET_ROOT / "AAES Dataset"
    return (dataset / f"aaes_optimisation_dataset_room_{room}",
            dataset / f"aaes_optimisation_dataset_target_room_{target}")


def position(path):
    """Return the 0-indexed (receiver, source) of a dataset (1-indexed) or optimisation (0-indexed) RIR."""
    receiver, source = map(int, re.search(r"_R(\d+)_S(\d+)\.wav$", path.name).groups())
    return (receiver - 1, source - 1) if path.name.startswith("H_SR_TEST") else (receiver, source)


def find_runs():
    """Return {combination: {ablation: {seed: run folder}}}."""
    runs = {}
    for combination_dir in sorted(ABLATION_DIR.iterdir(), key=lambda d: d.name):
        if not (combination_dir.is_dir() and re.fullmatch(r"R\d+T\d+", combination_dir.name)):
            continue
        runs[combination_dir.name] = defaultdict(dict)
        for run_dir in sorted(combination_dir.iterdir()):
            match = RUN_RE.match(run_dir.name)
            if run_dir.is_dir() and match:
                ablation, seed = match.group(1), int(match.group(2))
                runs[combination_dir.name][ablation][seed] = run_dir
    if not runs:
        raise SystemExit(f"No combination folders found in {ABLATION_DIR}")
    return runs


def collect_files(runs):
    """Return {(combination, condition, seed, group): [(path, target path at the same position)]}, where
    condition is PASSIVE_LABEL (seed None) or an ablation name."""
    files = {}
    for combination, ablations in runs.items():
        passive_dir, target_dir = dataset_dirs(combination)
        sources = {(PASSIVE_LABEL, None): (passive_dir, "H_SR_TEST_R*_S*.wav")}
        for ablation, seeds in ablations.items():
            for seed, run_dir in seeds.items():
                sources[(ablation, seed)] = (run_dir, "opt_ambi_test_R*_S*.wav")
        for group in POSITION_GROUPS:
            targets = {position(p): p for p in select_positions(sorted(target_dir.glob("H_SR_TEST_R*_S*.wav")), group)}
            for (condition, seed), (directory, pattern) in sources.items():
                paths = select_positions(sorted(directory.glob(pattern)), group)
                if not paths or {position(p) for p in paths} != set(targets):
                    raise SystemExit(f"The {group} RIRs of {directory} don't match the positions of {target_dir}")
                files[(combination, condition, seed, group)] = [(p, targets[position(p)]) for p in paths]
    return files


def rir_metrics(path):
    """Return {metric: value} for an RIR."""
    sample_rate, rir = read_w_channel(path)
    onset, _ = direct_sound(rir, sample_rate)
    edt, c80 = [], []
    for centre_freq in MID_BANDS:
        filtered = octave_bandpass(rir, sample_rate, centre_freq)
        edt.append(early_decay_time(filtered, sample_rate))
        c80.append(clarity(filtered, onset, sample_rate))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        normalised = rir / np.max(np.abs(rir))
        curvature = DSE.getCurvature(normalised, sample_rate)
        colouration = Colouration.getColouration(normalised, sample_rate, False)
    values = {
        "edt": np.mean(edt),
        "c80": np.mean(c80),
        "curvature": curvature,
        "colouration": colouration,
    }
    return {k: float(v) if np.isfinite(v) else np.nan for k, v in values.items()}


def compute_metrics(files):
    """Return {path: {metric: value}}, computing each unique RIR once."""
    paths = sorted({p for pairs in files.values() for pair in pairs for p in pair})
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=multiprocessing.get_context("fork")) as executor:
        print(f"Computing the metrics of {len(paths)} unique RIRs...")
        return dict(zip(paths, executor.map(rir_metrics, paths, chunksize=4)))


def run_maes(files, results):
    """Return {(combination, condition, seed, group): {metric: MAE over the positions}}."""
    maes = {}
    for key, pairs in files.items():
        maes[key] = {}
        for metric in METRICS:
            errors = np.array([abs(results[p][metric] - results[t][metric]) for p, t in pairs])
            missing = np.count_nonzero(~np.isfinite(errors))
            if missing:
                print(f"Warning: {missing}/{len(errors)} non-finite {metric} errors in {key}, left out")
            maes[key][metric] = np.nanmean(errors)
    return maes


def main_cell(maes, metric, group, condition):
    """Return (mean MAE over the combinations' MAIN_SEED runs, the combinations)."""
    values = {combination: v[metric] for (combination, c, seed, g), v in maes.items()
              if c == condition and g == group and seed in (None, MAIN_SEED)}
    return np.mean(list(values.values())), sorted(values, key=combination_sort_key)


def seeds_cell(maes, metric, group, condition):
    """Return (mean MAE over SEEDS_COMBINATION's seeds, sample std or None if one run, the seeds)."""
    values = {seed: v[metric] for (combination, c, seed, g), v in maes.items()
              if combination == SEEDS_COMBINATION and c == condition and g == group}
    std = np.std(list(values.values()), ddof=1) if len(values) > 1 else None
    return np.mean(list(values.values())), std, sorted(values, key=lambda s: -1 if s is None else s)


def condition_order(conditions):
    found = set(conditions) - {PASSIVE_LABEL}
    return [PASSIVE_LABEL] + [a for a in ABLATION_ORDER if a in found] + sorted(found - set(ABLATION_ORDER))


def write_table(output, conditions, cell):
    """Save a table whose cells are cell(metric, group, condition) -> (mean, std or None)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Positions", "Condition"] + [title for title, _ in METRICS.values()])
        for group, group_label in POSITION_GROUPS.items():
            for condition in conditions:
                cells = []
                for metric, (_, decimals) in METRICS.items():
                    mean, std = cell(metric, group, condition)
                    cells.append(f"{mean:.{decimals}f}" + (f" +/- {std:.{decimals}f}" if std is not None else ""))
                writer.writerow([group_label, condition] + cells)
    print(f"\nSaved {output}\n")
    with open(output, newline="") as f:
        rows = list(csv.reader(f))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  ".join(cell.ljust(w) for cell, w in zip(row, widths)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=str(OUTPUT_PATH),
                        help=f"CSV file of the seed {MAIN_SEED} table (default: %(default)s)")
    parser.add_argument("--seeds-output", default=str(SEEDS_OUTPUT_PATH),
                        help=f"CSV file of the {SEEDS_COMBINATION} seeds table (default: %(default)s)")
    args = parser.parse_args()

    runs = find_runs()
    print(f"Combinations: {', '.join(runs)}")
    files = collect_files(runs)
    results = compute_metrics(files)
    maes = run_maes(files, results)
    group = next(iter(POSITION_GROUPS))

    # Only the conditions run in every combination, so each row is a mean over the same rooms
    all_conditions = condition_order({c for _, c, _, _ in maes})
    conditions = [c for c in all_conditions if main_cell(maes, "edt", group, c)[1] == list(runs)]
    print(f"\nSeed {MAIN_SEED} runs averaged per condition ({', '.join(runs)}):")
    for condition in conditions:
        print(f"  {condition}")
    left_out = [c for c in all_conditions if c not in conditions]
    if left_out:
        print(f"Left out of the main table (not run in every combination): {', '.join(left_out)}")
    write_table(Path(args.output), conditions, lambda m, g, c: (main_cell(maes, m, g, c)[0], None))

    if SEEDS_COMBINATION not in runs:
        raise SystemExit(f"No {SEEDS_COMBINATION} folder found in {ABLATION_DIR}")
    seed_conditions = condition_order({c for k, c, _, _ in maes if k == SEEDS_COMBINATION})
    print(f"\n{SEEDS_COMBINATION} seeds per condition:")
    for condition in seed_conditions:
        seeds = seeds_cell(maes, "edt", group, condition)[2]
        print(f"  {condition:<22} {'-' if seeds == [None] else ', '.join(map(str, seeds))}")
    write_table(Path(args.seeds_output), seed_conditions, lambda m, g, c: seeds_cell(maes, m, g, c)[:2])


if __name__ == "__main__":
    main()
