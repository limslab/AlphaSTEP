"""Steps 03 and 08 - Train one main model per charge state (step 08: with ESM2 features)."""

import numpy as np

from ..config import MODEL_ARCHITECTURE, ensure_directories, normalize_charge_groups, require_file
from ..esm import check_features_current, read_metadata
from ..model import build_regressor
from ..paths import ESM_MODEL_TAG, MAIN_MODEL_TAG, step02_paths, step03_paths, step07_paths, step08_paths
from ..sequences import PeptideDataset, load_preprocessing
from ..targets import get_target
from ..training import free_gpu_memory, set_global_seed, train_regressor, write_best_checkpoint


def train_one_charge(spec, charge_group, use_esm, settings):
    set_global_seed(settings["random_seed"])

    data_paths = step02_paths(spec, charge_group)
    paths = step08_paths(spec, charge_group) if use_esm else step03_paths(spec, charge_group)
    model_tag = ESM_MODEL_TAG if use_esm else MAIN_MODEL_TAG
    require_file(data_paths["preprocessing"], "Run step 02 first, with this charge state in CHARGE_GROUPS (or remove it from CHARGE_GROUPS here).")
    ensure_directories(paths["best_checkpoint"])

    preprocessing = load_preprocessing(data_paths["preprocessing"])
    max_length = preprocessing["max_length"]
    target_name = preprocessing.get("target_name", "Target")

    esm_files = {"train": None, "val": None}
    esm_hidden_size = None
    if use_esm:
        esm_paths = step07_paths(spec, charge_group)
        require_file(esm_paths["metadata"], "Run step 07 first, with this charge state in CHARGE_GROUPS (or remove it from CHARGE_GROUPS here).")
        check_features_current(
            [esm_paths["esm_train"], esm_paths["esm_val"]],
            [data_paths[f"split_{s}"] for s in ("train", "val")],
        )
        metadata = read_metadata(esm_paths["metadata"])
        esm_hidden_size = int(metadata["esm_hidden_size"])
        esm_files = {"train": esm_paths["esm_train"], "val": esm_paths["esm_val"]}

    train_dataset = PeptideDataset(
        data_paths["x_train"], data_paths["y_train"], data_paths["mask_train"], esm_files["train"]
    )
    val_dataset = PeptideDataset(
        data_paths["x_val"], data_paths["y_val"], data_paths["mask_val"], esm_files["val"]
    )
    x_train_shape = np.load(data_paths["x_train"], mmap_mode="r").shape
    input_size = x_train_shape[-1]

    print("Training configuration:", flush=True)
    print(f"  target: {target_name}", flush=True)
    print(f"  charge group: {charge_group}", flush=True)
    print(f"  model tag: {model_tag}", flush=True)
    print(f"  one-hot train shape: {x_train_shape}", flush=True)
    if use_esm:
        print(f"  ESM2 train shape: {np.load(esm_files['train'], mmap_mode='r').shape}", flush=True)
        print(f"  ESM2 model: {metadata['esm_model']} (hidden size {esm_hidden_size})", flush=True)
        print(f"  ESM2 dropout: {settings['esm_dropout']}", flush=True)
    print(f"  validation samples: {len(val_dataset)}", flush=True)
    for key in ("batch_size", "num_workers", "learning_rate", "weight_decay", "max_epochs", "patience"):
        print(f"  {key.replace('_', ' ')}: {settings[key]}", flush=True)
    print(f"  architecture: {MODEL_ARCHITECTURE}", flush=True)

    model = build_regressor(
        input_size,
        max_length,
        preprocessing,
        settings["learning_rate"],
        settings["weight_decay"],
        esm_feature_size=esm_hidden_size,
        esm_dropout=settings.get("esm_dropout", 0.10),
    )

    best_model_path = train_regressor(
        model,
        train_dataset,
        val_dataset,
        checkpoint_dir=paths["checkpoint_dir"],
        log_dir=paths["log_dir"],
        log_name=paths["log_name"],
        batch_size=settings["batch_size"],
        num_workers=settings["num_workers"],
        max_epochs=settings["max_epochs"],
        patience=settings["patience"],
        print_every_n_batches=settings["print_every_n_batches"],
        random_seed=settings["random_seed"],
    )
    stored = write_best_checkpoint(paths["best_checkpoint"], best_model_path, spec.root)
    print(f"Best checkpoint: {stored}", flush=True)
    print(f"Saved best checkpoint path to {paths['best_checkpoint']}", flush=True)

    del model
    free_gpu_memory()


def run(target, charge_groups, use_esm=False, **settings):
    """Train one model per charge group.

    ``settings``: random_seed, batch_size, num_workers, learning_rate,
    weight_decay, max_epochs, patience, print_every_n_batches, and (step 08)
    esm_dropout.
    """
    spec = get_target(target)
    charge_groups = normalize_charge_groups(charge_groups)
    kind = "ESM2-augmented" if use_esm else "main"
    for charge_group in charge_groups:
        print(f"\n=== Training the {kind} {spec.display_name} model for charge {charge_group}+ ===", flush=True)
        train_one_charge(spec, charge_group, use_esm, settings)
    print(f"\nAll {kind} {spec.display_name} models finished.", flush=True)
