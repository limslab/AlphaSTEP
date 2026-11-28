"""Step 10 - Per-residue Shapley analysis of the final classifier.

Purpose
-------
Explain the D-class logit of the step-07 model for each residue of each
peptide. The model is not retrained.

Method: model-agnostic, grouped interventional permutation Shapley values,
estimated by Monte Carlo (not DeepExplainer, gradients, or attention weights;
the ``shap`` package is not needed).
* Every residue position is one feature; its one-hot channels are replaced
  together.
* For each background sequence, positions are switched to the target residue
  in a random order and the marginal logit changes are accumulated. Each
  random order is paired with its reverse order to reduce variance.
* Length and padding are fixed, so the values describe the contribution of
  residue identity at a given length, not of the length itself.
* Backgrounds are real training sequences of the same length. If none exists,
  synthetic sequences sampled from the training residue composition are used
  (BACKGROUND_FALLBACK = "composition") and marked in the outputs.

base_value + sum(residue contributions) = target logit. This additivity check
only verifies numerical consistency; it does not prove that the Monte Carlo
estimate has converged or that the effects are causal. Check stability with
more backgrounds/permutations and other seeds. Base values can differ between
lengths.

Example sequences (figure "sequence examples"): EXAMPLE_ROWS uses real Excel
row numbers (row 2 is the first data row). If None, the sequences with the
lowest, closest-to-0.5, and highest predicted probability are shown; they are
never chosen by SHAP magnitude. The amino-acid violin plot uses every
explained residue.

Inputs
------
outputs/06_screened_dataset_charge<g>.xlsx          Step 06 (default INPUT_FILE; column x)
intermediate_files/06_split_train_charge<g>.xlsx    Step 06 (background sequences)
intermediate_files/07_preprocessing_charge<g>.pkl   Step 07
intermediate_files/07_best_checkpoint_charge<g>.txt Step 07

Outputs (outputs/)
-------
10_shap_residue_values_charge<g>.csv          One row per explained residue
10_shap_sequence_summary_charge<g>.csv        One row per explained sequence
10_shap_amino_acid_summary_charge<g>.csv      Statistics per amino acid
10_shap_rejected_rows_charge<g>.csv           Input/background rows that were rejected
10_shap_run_metadata_charge<g>.json           Configuration and provenance
10_shap_fig_*_charge<g>.{pdf,png}             Figures

Usage
-----
python 10_shap_analysis.py
CPU execution is the default to improve numerical stability and result reproducibility.
For a quick pilot run, set SAMPLES = 5, BACKGROUND_SIZE = 4, PERMUTATIONS = 1.
"""

import json
from pathlib import Path
from types import SimpleNamespace

# Import torch (via alphastep) before pandas/scikit-learn to avoid DLL conflicts on Windows.
import torch

import numpy as np

from alphastep.config import PROJECT_ROOT, RANDOM_SEED, current_charge_group, ensure_directories
from alphastep.paths import step03_paths, step07_paths, step10_paths

# =============================================================================
# Configuration
# =============================================================================

CHARGE_GROUP = None             # None = alphastep.config.CHARGE_GROUP; or "2" / "3" / "4"

# File paths: None = pipeline default (see "Inputs"); relative paths are resolved from the project root.
INPUT_FILE = None               # None = step-06 screened dataset; or an Excel file path
BACKGROUND_FILE = None          # background reference sequences
CHECKPOINT_FILE = None          # None = best step-07 checkpoint; or a .ckpt path
PREPROCESSING_FILE = None       # None = step-07 preprocessing; or a .pkl path
SEQUENCE_COLUMN = None          # None = detect automatically; or "Sequence" / "x"
BACKGROUND_SEQUENCE_COLUMN = None

# Computation
SAMPLES = 0                     # number of randomly sampled sequences; 0 = all valid input rows
BACKGROUND_SIZE = 16            # maximum number of background sequences per length
PERMUTATIONS = 2                # random permutation pairs per background (forward + reverse)
BACKGROUND_FALLBACK = "composition"  # no same-length background: "composition" = synthetic, "error" = stop
BATCH_SIZE = 128                # model inference batch size
SEED = RANDOM_SEED
DEVICE = "cpu"                  # fixed CPU execution improves numerical stability and reproducibility
ADDITIVITY_ATOL = 1e-4          # absolute tolerance of the logit additivity check

# Figures
EXAMPLE_ROWS = None             # None = automatic; or e.g. [2, 15, 28] (Excel row numbers)
MAX_EXAMPLES = 3                # number of automatic example sequences
DPI = 300                       # PNG resolution; PDFs are vector graphics

STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"
SEQUENCE_COLUMN_FALLBACKS = ("x", "sequence", "seq", "peptide", "peptidesequence")

# =============================================================================
# Configuration handling
# =============================================================================


def build_config(overrides=None):
    """Collect and validate the configuration; ``overrides`` is for programmatic use and tests."""
    values = {
        "input": INPUT_FILE,
        "background": BACKGROUND_FILE,
        "checkpoint": CHECKPOINT_FILE,
        "preprocessing": PREPROCESSING_FILE,
        "sequence_column": SEQUENCE_COLUMN,
        "background_sequence_column": BACKGROUND_SEQUENCE_COLUMN,
        "charge_group": CHARGE_GROUP,
        "samples": SAMPLES,
        "background_size": BACKGROUND_SIZE,
        "permutations": PERMUTATIONS,
        "background_fallback": BACKGROUND_FALLBACK,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "device": DEVICE,
        "additivity_atol": ADDITIVITY_ATOL,
        "example_rows": EXAMPLE_ROWS,
        "max_examples": MAX_EXAMPLES,
        "dpi": DPI,
    }
    if overrides is not None:
        unknown = set(overrides) - set(values)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        values.update(overrides)
    for key in ("samples", "seed", "background_size", "permutations", "batch_size", "max_examples", "dpi"):
        minimum = 0 if key in ("samples", "seed") else 1
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    for key, choices in (("charge_group", (None, "2", "3", "4")),
                         ("device", ("auto", "cpu", "cuda")),
                         ("background_fallback", ("composition", "error"))):
        if values[key] not in choices:
            raise ValueError(f"{key} must be one of {choices}")
    tolerance = values["additivity_atol"]
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("additivity_atol must be finite and > 0")
    rows = values["example_rows"]
    if rows is not None:
        if not isinstance(rows, (list, tuple)) or any(isinstance(row, bool) or not isinstance(row, int) or row < 2 for row in rows):
            raise ValueError("example_rows must be None or a list of Excel row numbers >= 2")
        values["example_rows"] = list(rows)
    for key in ("sequence_column", "background_sequence_column"):
        if values[key] is not None and (not isinstance(values[key], str) or not values[key].strip()):
            raise ValueError(f"{key} must be None or a nonempty column name")
    for key in ("input", "background", "checkpoint", "preprocessing"):
        value = values[key]
        if value is not None:
            if not isinstance(value, (str, Path)) or not str(value).strip():
                raise ValueError(f"{key} must be None or a nonempty path")
            path = Path(value).expanduser()
            values[key] = path if path.is_absolute() else PROJECT_ROOT / path
    return SimpleNamespace(**values)


# =============================================================================
# Input data
# =============================================================================


def load_sequences(path, column, alphabet, max_length):
    """Return valid sequence records, rejected rows, and the sequence column name."""
    import pandas as pd
    from alphastep.sequences import normalize_column_key

    frame = pd.read_excel(path, sheet_name=0)
    if column is None:
        column = next((c for c in frame.columns if normalize_column_key(c) == "sequence"), None)
        if column is None:
            aliases = {str(c).strip().lower(): c for c in frame.columns}
            column = next((aliases[a] for a in SEQUENCE_COLUMN_FALLBACKS if a in aliases), None)
    if column not in frame.columns:
        raise ValueError(f"{path}: cannot identify sequence column; specify it explicitly. Columns: {list(frame.columns)}")
    valid, rejected = [], []
    allowed = set(alphabet) - {"*"}
    for index, value in enumerate(frame[column]):
        row = index + 2
        sequence = "" if pd.isna(value) else str(value).strip().upper()
        reason = None
        if not sequence or sequence in ("NAN", "NONE"):
            reason = "empty_sequence"
        elif len(sequence) > max_length:
            reason = f"length_exceeds_{max_length} (not silently truncated)"
        elif set(sequence) - allowed:
            reason = "unsupported_characters: " + "".join(sorted(set(sequence) - allowed))
        if reason:
            rejected.append({"source": str(path), "input_row": row, "sequence": sequence, "reason": reason})
        else:
            valid.append({"input_row": row, "sequence": sequence})
    if not valid:
        raise ValueError(f"{path}: no valid sequences (rejected {len(rejected)} rows)")
    return valid, rejected, str(column)


def select_records(records, samples, example_rows, rng):
    """Randomly select ``samples`` records, always including the requested example rows."""
    by_row = {record["input_row"]: record for record in records}
    required = list(dict.fromkeys(example_rows or []))
    missing = [row for row in required if row not in by_row]
    if missing:
        raise ValueError(f"Example rows missing or invalid: {missing}")
    if samples and samples < len(required):
        raise ValueError("SAMPLES must be large enough to include all EXAMPLE_ROWS")
    if samples == 0 or samples >= len(records):
        return records[:]
    remaining = [record for record in records if record["input_row"] not in required]
    indices = rng.choice(len(remaining), size=samples - len(required), replace=False)
    chosen = [by_row[row] for row in required] + [remaining[int(i)] for i in indices]
    return sorted(chosen, key=lambda record: record["input_row"])


def make_backgrounds(training_sequences, lengths, size, fallback, rng):
    """Use real equal-length references, otherwise explicit composition references."""
    from collections import Counter, defaultdict

    by_length = defaultdict(list)
    counts = Counter()
    for sequence in training_sequences:
        by_length[len(sequence)].append(sequence)
        counts.update(sequence)
    residues = sorted(counts)
    probabilities = np.array([counts[aa] for aa in residues], dtype=float)
    probabilities /= probabilities.sum()
    result, modes = {}, {}
    for length in sorted(set(lengths)):
        candidates = by_length[length]
        if candidates:
            indices = rng.choice(len(candidates), size=min(size, len(candidates)), replace=False)
            result[length] = [candidates[int(i)] for i in indices]
            modes[length] = "same_length_training_sequences"
        elif fallback == "error":
            raise ValueError(f"No length-{length} training background. Set BACKGROUND_FALLBACK = 'composition' to allow synthetic references.")
        else:
            result[length] = ["".join(rng.choice(residues, size=length, p=probabilities)) for _ in range(size)]
            modes[length] = "synthetic_training_residue_composition"
            print(f"WARNING: length {length}: no same-length training sequence; using composition-sampled references.", flush=True)
    return result, modes


# =============================================================================
# Shapley estimation
# =============================================================================


def checked_predictions(predict, sequences):
    values = np.asarray(predict(sequences), dtype=np.float64).reshape(-1)
    if values.shape != (len(sequences),) or not np.all(np.isfinite(values)):
        raise RuntimeError("Predictor must return one finite logit for each sequence.")
    return values


def permutation_shap(sequence, backgrounds, predict, permutations, rng):
    """Estimate grouped interventional Shapley values for a finite reference set.

    v(S) = mean_b f(target at S, background b elsewhere), at fixed length.
    Uniform random permutations allocate interaction effects to positions. A reverse
    path is paired with each forward path for variance reduction. No one-hot channel
    is interpolated independently and no padding position participates in the game.
    """
    length = len(sequence)
    if not sequence or not backgrounds or permutations < 1:
        raise ValueError("Nonempty target/background and positive permutations required.")
    if any(len(background) != length for background in backgrounds):
        raise ValueError("All references must have the same length as the target.")
    endpoints = checked_predictions(predict, backgrounds + [sequence])
    baseline = float(endpoints[:-1].mean())
    prediction = float(endpoints[-1])
    contributions = np.zeros(length, dtype=np.float64)
    paths = 0
    max_endpoint_error = 0.0
    for background_index, background in enumerate(backgrounds):
        for _ in range(permutations):
            order = rng.permutation(length)
            states = []
            for path_order in (order, order[::-1]):
                state = list(background)
                states.append(background)
                for position in path_order:
                    state[int(position)] = sequence[int(position)]
                    states.append("".join(state))
            values = checked_predictions(predict, states).reshape(2, length + 1)
            max_endpoint_error = max(max_endpoint_error,
                                     float(np.max(np.abs(values[:, 0] - endpoints[background_index]))),
                                     float(np.max(np.abs(values[:, -1] - prediction))))
            for path_order, path_values in zip((order, order[::-1]), values):
                contributions[path_order] += np.diff(path_values)
                paths += 1
    contributions /= paths
    residual = prediction - baseline - float(contributions.sum())
    return {"values": contributions, "base_value": baseline, "logit": prediction,
            "additivity_residual": residual, "max_endpoint_error": max_endpoint_error,
            "n_paths": paths}


class SequenceLogitPredictor:
    """Callable that maps a list of sequences to model logits."""

    def __init__(self, model, preprocessing, device, batch_size):
        self.model = model
        self.preprocessing = preprocessing
        self.device = device
        self.batch_size = batch_size

    def __call__(self, sequences):
        from alphastep.sequences import padding_mask, transform_sequences

        outputs = []
        max_length = int(self.preprocessing["max_length"])
        with torch.inference_mode():
            for start in range(0, len(sequences), self.batch_size):
                batch = sequences[start:start + self.batch_size]
                encoded = transform_sequences(batch, self.preprocessing["encoder"], max_length)
                mask = padding_mask(batch, max_length)
                values = self.model(torch.from_numpy(encoded).to(self.device), x_esm=None,
                                    padding_mask=torch.from_numpy(mask).to(self.device))
                outputs.append(values.detach().cpu().numpy().reshape(-1))
        return np.concatenate(outputs) if outputs else np.empty(0)


# =============================================================================
# Figures
# =============================================================================


def choose_examples(summaries, rows, max_examples):
    """Indices of the example sequences: requested rows, or lowest/closest-to-0.5/highest P(D)."""
    if rows:
        by_row = {summary["input_row"]: i for i, summary in enumerate(summaries)}
        return [by_row[row] for row in dict.fromkeys(rows)]
    probabilities = np.array([summary["D_probability"] for summary in summaries])
    candidates = [int(probabilities.argmin()), int(np.abs(probabilities - 0.5).argmin()), int(probabilities.argmax())]
    candidates += list(np.argsort(probabilities))
    selected, seen = [], set()
    for index in candidates:
        sequence = summaries[int(index)]["sequence"]
        if sequence not in seen:
            selected.append(int(index))
            seen.add(sequence)
        if len(selected) >= max_examples:
            break
    return selected


def draw_position_panel(ax, summary, values, limit):
    """Bar chart of residue contributions in sequence order."""
    from matplotlib import colormaps
    from matplotlib.colors import Normalize

    sequence = summary["sequence"]
    positions = np.arange(1, len(sequence) + 1)
    colors = colormaps["RdBu_r"](Normalize(-limit, limit)(values))
    ax.bar(positions, values, color=colors, width=0.85, edgecolor="none")
    ax.axhline(0, color="0.3", linewidth=0.7)
    ax.set_xlim(0.3, len(sequence) + 0.7)
    ax.set_ylim(-limit * 1.2, limit * 1.2)
    ax.set_xticks(positions)
    ax.set_xticklabels(list(sequence), fontsize=max(5, min(10, 320 / len(sequence))))
    ax.set_xlabel("Residue (N to C terminus; each tick is one position)", fontsize=9)
    ax.set_ylabel("SHAP value\n(D-class logit)", fontsize=9)
    ax.set_title(f"Input row {summary['input_row']} | P(D)={summary['D_probability']:.3f} | "
                 f"logit={summary['logit']:.3f} | base={summary['base_value']:.3f}", loc="left", fontsize=10)
    for position in np.argsort(np.abs(values))[-min(3, len(sequence)):]:
        value = values[position]
        ax.annotate(f"{sequence[position]}{position + 1}: {value:+.2f}",
                    (position + 1, value), xytext=(0, 5 if value >= 0 else -5),
                    textcoords="offset points", ha="center", va="bottom" if value >= 0 else "top", fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)


def draw_force_panel(ax, summary, values, x_limits):
    """Force-style stacks meet at the model logit; segment widths are absolute attributions.

    Positive stack spans [f(x)-sum(phi+), f(x)], negative stack spans
    [f(x), f(x)+sum(abs(phi-))]. The base is marked separately, not confused
    with either outer stack endpoint. Positions are grouped by contribution sign;
    the full original sequence and positional bar chart preserve sequence order.
    """
    import textwrap
    from matplotlib.patches import Polygon

    prediction = summary["logit"]
    sequence = summary["sequence"]
    span = x_limits[1] - x_limits[0]
    centers = {}
    for positive, color in ((True, "#f43b64"), (False, "#438fca")):
        indices = [i for i, value in enumerate(values) if (value > 0 if positive else value < 0)]
        indices.sort(key=lambda i: abs(values[i]), reverse=True)
        cursor = prediction
        for index in indices:
            width = abs(float(values[index]))
            left, right = (cursor - width, cursor) if positive else (cursor, cursor + width)
            head = min(width * 0.3, span * 0.009)
            if positive:
                vertices = [(left, 0.40), (right - head, 0.40), (right, 0.53),
                            (right - head, 0.66), (left, 0.66), (left + head, 0.53)]
                cursor = left
            else:
                vertices = [(right, 0.40), (left + head, 0.40), (left, 0.53),
                            (left + head, 0.66), (right, 0.66), (right - head, 0.53)]
                cursor = right
            ax.add_patch(Polygon(vertices, closed=True, facecolor=color, edgecolor="white", linewidth=0.5))
            centers[index] = ((left + right) / 2, color)
    # Label only the largest contributions; the CSV/position plot retains every residue.
    strongest = [int(i) for i in np.argsort(np.abs(values))[::-1] if abs(values[i]) > 1e-12][:4]
    strongest.sort(key=lambda i: centers[i][0])
    for rank, index in enumerate(strongest):
        x, color = centers[index]
        label_x = x_limits[0] + span * (rank + 1) / (len(strongest) + 1)
        ax.annotate(f"{sequence[index]}{index + 1} ({values[index]:+.2f})", xy=(x, 0.40),
                    xytext=(label_x, 0.18 if rank % 2 == 0 else 0.05), ha="center", va="center",
                    fontsize=7, color=color, arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6})
    ax.plot([prediction, prediction], [0.68, 0.79], color="black", linewidth=0.8)
    ax.text(prediction, 0.80, f"f(x)={prediction:.3f}", ha="center", fontsize=8)
    ax.plot([summary["base_value"], summary["base_value"]], [0.29, 0.72],
            color="0.35", linewidth=0.8, linestyle=":")
    ax.text(0.0, 1.05, f"Row {summary['input_row']} | P(D)={summary['D_probability']:.3f} | base={summary['base_value']:.3f}\n"
            + textwrap.fill(sequence, width=55), transform=ax.transAxes, fontsize=8, va="bottom")
    ax.set_xlim(*x_limits)
    ax.set_ylim(-0.05, 1.04)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel("D-class logit (not probability)", fontsize=9)
    ax.spines[["left", "top", "right"]].set_visible(False)


def draw_violin_panel(ax, residue_frame):
    """Distribution of residue SHAP values per amino acid, ordered by signed mean."""
    import inspect
    from matplotlib import colormaps

    # Support older and current Matplotlib without triggering the deprecated 'vert' parameter.
    violin_orientation = ({"orientation": "horizontal"} if "orientation" in inspect.signature(ax.violinplot).parameters
                          else {"vert": False})
    box_orientation = ({"orientation": "horizontal"} if "orientation" in inspect.signature(ax.boxplot).parameters
                       else {"vert": False})
    amino_acids = list(STANDARD_AA) + sorted(set(residue_frame["amino_acid"]) - set(STANDARD_AA))
    groups = {aa: residue_frame.loc[residue_frame["amino_acid"] == aa, "shap_value"].to_numpy() for aa in amino_acids}
    # Signed mean from low to high; absent amino acids at the bottom.
    amino_acids.sort(key=lambda aa: (float(groups[aa].mean()) if len(groups[aa]) else float("inf"), aa))
    arrays = [groups[aa] for aa in amino_acids]
    for index, values in enumerate(arrays, 1):
        if len(values) == 0:
            continue
        color = colormaps["Spectral"]((index - 1) / max(1, len(arrays) - 1))
        # KDE is undefined for a singleton or constant distribution.
        if len(values) > 1 and float(np.ptp(values)) > 1e-12:
            violin = ax.violinplot([values], positions=[index], widths=0.85,
                                   showmeans=False, showmedians=False, showextrema=False, **violin_orientation)
            body = violin["bodies"][0]
            body.set_facecolor(color)
            body.set_edgecolor("0.4")
            body.set_alpha(0.85)
            ax.boxplot([values], positions=[index], widths=0.13, showfliers=False,
                       manage_ticks=False, medianprops={"color": "black"},
                       whiskerprops={"color": "0.25"}, capprops={"color": "0.25"}, **box_orientation)
        else:
            ax.plot([values[0], values[0]], [index - 0.18, index + 0.18], color=color, linewidth=2)
    ax.axvline(0, color="0.5", linewidth=0.7, linestyle="--")
    ax.set_yticks(range(1, len(amino_acids) + 1))
    ax.set_yticklabels([f"{aa}  (n={len(values)})" for aa, values in zip(amino_acids, arrays)], fontsize=8)
    ax.set_ylim(len(amino_acids) + 0.7, 0.3)
    ax.set_xlabel("SHAP value (D-class logit)")
    ax.set_ylabel("Amino acid (ordered by signed mean)")
    ax.set_title("b  Amino-acid contributions", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)


def save_figures(paths, summaries, attributions, residue_frame, examples, dpi):
    """Draw the four figures and save each as PDF and PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    limit = max(max(float(np.max(np.abs(attributions[i]))) for i in examples), 0.01)
    width = max(12, min(24, max(len(summaries[i]["sequence"]) for i in examples) * 0.22))
    endpoints = []
    for i in examples:
        values = attributions[i]
        endpoints.extend([summaries[i]["logit"] - float(values[values > 0].sum()),
                          summaries[i]["logit"] - float(values[values < 0].sum()), summaries[i]["base_value"]])
    padding = max(float(np.ptp(endpoints)) * 0.12, 0.1)
    x_limits = (min(endpoints) - padding, max(endpoints) + padding)
    note = "Permutation Shapley; fixed length. Red: toward D; blue: toward L. Not CCS. n = residue occurrences."
    fig_a, axes = plt.subplots(len(examples), 1, figsize=(10, 2.5 * len(examples) + 0.8), squeeze=False)
    for ax, i in zip(axes[:, 0], examples):
        draw_force_panel(ax, summaries[i], attributions[i], x_limits)
    fig_a.suptitle("a  Sequence-specific residue contributions", fontweight="bold")
    fig_a.text(0.5, 0.01, note, ha="center", fontsize=8)
    fig_a.tight_layout(rect=(0, 0.045, 1, 0.96))

    fig_b, ax_b = plt.subplots(figsize=(7, 8))
    draw_violin_panel(ax_b, residue_frame)
    fig_b.text(0.5, 0.01, "Length-specific references; sparse/absent residues are not KDE-estimated.", ha="center", fontsize=8)
    fig_b.tight_layout(rect=(0, 0.04, 1, 1))

    fig_ab = plt.figure(figsize=(14, max(8, 2.5 * len(examples) + 0.8)))
    grid = fig_ab.add_gridspec(len(examples), 2, width_ratios=[1.4, 1])
    for row, i in enumerate(examples):
        ax = fig_ab.add_subplot(grid[row, 0])
        draw_force_panel(ax, summaries[i], attributions[i], x_limits)
        if row == 0:
            ax.text(-0.07, 1.28, "a", transform=ax.transAxes, fontweight="bold", fontsize=14)
    draw_violin_panel(fig_ab.add_subplot(grid[:, 1]), residue_frame)
    fig_ab.text(0.5, 0.008, note, ha="center", fontsize=8)
    fig_ab.tight_layout(rect=(0, 0.04, 1, 0.97), w_pad=3.0, h_pad=3.0)

    fig_positions, axes = plt.subplots(len(examples), 1, figsize=(width, 2.8 * len(examples) + 0.7), squeeze=False)
    for ax, i in zip(axes[:, 0], examples):
        draw_position_panel(ax, summaries[i], attributions[i], limit)
    fig_positions.suptitle("Residue contributions in original sequence order", fontweight="bold")
    fig_positions.text(0.5, 0.01, note, ha="center", fontsize=8)
    fig_positions.tight_layout(rect=(0, 0.045, 1, 0.96))
    for figure, key in ((fig_a, "fig_sequence"), (fig_b, "fig_violin"),
                        (fig_ab, "fig_combined"), (fig_positions, "fig_position")):
        base = Path(paths[key])
        figure.savefig(base.with_name(base.name + ".pdf"), bbox_inches="tight")
        figure.savefig(base.with_name(base.name + ".png"), dpi=dpi, bbox_inches="tight")
        plt.close(figure)


# =============================================================================
# Main
# =============================================================================


def resolve_checkpoint(model_paths):
    """Best step-07 checkpoint, or the newest one if the record is unavailable."""
    pointer = Path(model_paths["best_checkpoint"])
    if pointer.exists():
        raw = pointer.read_text(encoding="utf-8-sig").strip()
        if raw:
            candidate = Path(raw)
            candidate = candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
            if candidate.exists():
                return candidate
    candidates = sorted(Path(model_paths["checkpoint_dir"]).glob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if candidates:
        print(f"WARNING: best-checkpoint record unavailable; using latest screened checkpoint: {candidates[0]}", flush=True)
        return candidates[0]
    return None


def main(config=None):
    args = build_config(config)
    from alphastep.model import EnsembleClassifier
    from alphastep.sequences import AA_ALPHABET, load_preprocessing
    from alphastep.training import set_global_seed
    import pandas as pd

    group = args.charge_group or current_charge_group()
    paths = step10_paths(group)
    model_paths = step07_paths(group)
    input_path = args.input or Path(paths["input"])
    background_path = args.background or Path(paths["background"])
    preprocessing_path = args.preprocessing or Path(model_paths["preprocessing"])
    if args.preprocessing is None and not preprocessing_path.exists():
        preprocessing_path = Path(step03_paths(group)["preprocessing"])
        print(f"Screened preprocessing absent; using the step-03 preprocessing: {preprocessing_path}", flush=True)
    checkpoint_path = args.checkpoint or resolve_checkpoint(model_paths)
    missing = [str(path) for path in (input_path, background_path, preprocessing_path) if not path.is_file()]
    if checkpoint_path is None or not checkpoint_path.is_file():
        missing.append(str(checkpoint_path or model_paths["best_checkpoint"]) + " (step-07 checkpoint required)")
    if missing:
        raise FileNotFoundError("Missing analysis inputs. Run steps 06 and 07, or set the file paths explicitly:\n" + "\n".join(missing))

    set_global_seed(args.seed)
    sample_rng, background_rng, path_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(args.seed).spawn(3)]
    preprocessing = load_preprocessing(preprocessing_path)
    if str(preprocessing.get("charge_group")) != group:
        raise ValueError("Preprocessing charge_group does not match requested group.")
    if preprocessing.get("use_esm", False) or preprocessing.get("task_type") != "binary_classification":
        raise ValueError("Step 10 supports the sequence-only binary classifier, not ESM/regression preprocessing.")
    alphabet = list(preprocessing["encoder"].categories_[0])
    if alphabet != AA_ALPHABET:
        raise ValueError("Encoder channel order differs from the model's AA_ALPHABET.")
    max_length = int(preprocessing["max_length"])
    records, rejected, input_column = load_sequences(input_path, args.sequence_column, alphabet, max_length)
    background_records, background_rejected, background_column = load_sequences(background_path, args.background_sequence_column, alphabet, max_length)
    selected = select_records(records, args.samples, args.example_rows, sample_rng)
    backgrounds, modes = make_backgrounds([r["sequence"] for r in background_records],
                                         [len(r["sequence"]) for r in selected], args.background_size,
                                         args.background_fallback, background_rng)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("DEVICE = 'cuda', but CUDA is unavailable.")
    device = torch.device("cuda:0" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    model = EnsembleClassifier.load_from_checkpoint(str(checkpoint_path), map_location=device)
    model.to(device).eval()
    if model.esm_projection is not None:
        raise ValueError("The checkpoint requires ESM features, which step 10 does not support.")
    if int(model.hparams.input_size) != len(alphabet) or int(model.hparams.cnn_sequence_size) != max_length:
        raise ValueError("Checkpoint input dimensions do not match preprocessing.")
    predict = SequenceLogitPredictor(model, preprocessing, device, args.batch_size)
    n_evaluations = sum(len(backgrounds[len(r["sequence"])]) * args.permutations * 2 * (len(r["sequence"]) + 1)
                        + len(backgrounds[len(r["sequence"])]) + 1 for r in selected)
    print(f"Checkpoint: {checkpoint_path}\nInput: {input_path}\nBackground: {background_path}\n"
          f"Device: {device}; selected sequences: {len(selected)}; rejected input/background: {len(rejected)}/{len(background_rejected)}\n"
          f"Planned model evaluations: {n_evaluations:,}. Use a small SAMPLES pilot first.", flush=True)

    summaries, attributions, residues = [], [], []
    for index, record in enumerate(selected, 1):
        sequence = record["sequence"]
        references = backgrounds[len(sequence)]
        result = permutation_shap(sequence, references, predict, args.permutations, path_rng)
        tolerance = args.additivity_atol + 1e-5 * abs(result["logit"])
        if abs(result["additivity_residual"]) > tolerance or result["max_endpoint_error"] > tolerance:
            raise RuntimeError(f"Row {record['input_row']}: additivity/endpoint check failed: {result}")
        probability = float(1.0 / (1.0 + np.exp(-np.clip(result["logit"], -709, 709))))
        summary = {**record, "length": len(sequence), "logit": result["logit"], "D_probability": probability,
                   "predicted_label": int(result["logit"] >= 0), "base_value": result["base_value"],
                   "shap_sum": float(result["values"].sum()), "additivity_residual": result["additivity_residual"],
                   "max_endpoint_error": result["max_endpoint_error"], "n_paths": result["n_paths"],
                   "background_count": len(references), "background_mode": modes[len(sequence)]}
        summaries.append(summary)
        attributions.append(result["values"])
        for position, (amino_acid, value) in enumerate(zip(sequence, result["values"]), 1):
            residues.append({"input_row": record["input_row"], "sequence": sequence, "length": len(sequence),
                             "position": position, "amino_acid": amino_acid, "shap_value": float(value)})
        print(f"[{index}/{len(selected)}] row={record['input_row']} length={len(sequence)} P(D)={probability:.4f} "
              f"additivity_residual={result['additivity_residual']:.2e}", flush=True)

    ensure_directories(paths["metadata"])
    residue_frame = pd.DataFrame(residues)
    summary_frame = pd.DataFrame(summaries)
    examples = choose_examples(summaries, args.example_rows, args.max_examples)
    summary_frame["is_example_sequence"] = [i in examples for i in range(len(summaries))]
    residue_frame.to_csv(paths["residue_values"], index=False, encoding="utf-8-sig")
    summary_frame.to_csv(paths["sequence_summary"], index=False, encoding="utf-8-sig")
    amino_summary = residue_frame.groupby("amino_acid")["shap_value"].agg(
        count="count", mean="mean", median="median", std="std", minimum="min", maximum="max",
        mean_abs=lambda values: values.abs().mean(), q25=lambda values: values.quantile(0.25),
        q75=lambda values: values.quantile(0.75))
    amino_summary.to_csv(paths["amino_acid_summary"], encoding="utf-8-sig")
    pd.DataFrame(rejected + background_rejected, columns=["source", "input_row", "sequence", "reason"]).to_csv(
        paths["rejected_rows"], index=False, encoding="utf-8-sig")
    overlap = len(set(r["sequence"] for r in selected) & set(r["sequence"] for r in background_records))
    if overlap:
        print(f"WARNING: {overlap} unique explained sequences also occur in the background source; do not describe this as an independent test set.", flush=True)
    metadata = {
        "method": "grouped interventional permutation Shapley, paired forward/reverse Monte Carlo",
        "output_explained": "D-class logit; positive=toward D, negative=toward L relative to length-specific background",
        "length_policy": "length and padding fixed; no attribution to length or padding; overlong inputs rejected",
        "background_policy": "equal-length training references; if absent, explicit synthetic training-composition references",
        "limitations": ["Not DeepExplainer; not causal effects.",
                        "Additivity does not establish Monte Carlo convergence; repeat with larger budgets and different seeds.",
                        "Perturbed sequences can be outside the training distribution.",
                        "Violin samples are residue occurrences, not independent peptides; pooling mixes length-specific baselines."],
        "configuration": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "checkpoint": str(checkpoint_path.resolve()), "preprocessing": str(preprocessing_path.resolve()),
        "input": str(input_path.resolve()), "background": str(background_path.resolve()),
        "input_sequence_column": input_column, "background_sequence_column": background_column,
        "charge_group": group, "device": str(device), "max_length": max_length,
        "valid_input_rows": len(records), "explained_rows": len(selected), "background_rows": len(background_records),
        "selected_input_rows": [r["input_row"] for r in selected], "example_rows": [summaries[i]["input_row"] for i in examples],
        "background_modes_by_length": modes, "background_sequences_by_length": backgrounds,
        "input_background_unique_sequence_overlap": overlap, "model_evaluations": n_evaluations,
        "max_abs_additivity_residual": float(summary_frame["additivity_residual"].abs().max()),
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    Path(paths["metadata"]).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    save_figures(paths, summaries, attributions, residue_frame, examples, args.dpi)
    print(f"Done. PDF / PNG / CSV / metadata saved to: {Path(paths['metadata']).parent}", flush=True)


if __name__ == "__main__":
    main()
