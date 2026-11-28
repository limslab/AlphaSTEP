"""Step 06 - Evaluate the AlphaPeptDeep baseline models on the test split."""

import pandas as pd

from .. import peptdeep
from ..config import ensure_directories, normalize_charge_groups, require_file
from ..paths import step02_paths, step05_paths, step06_paths
from ..sequences import load_preprocessing
from ..targets import get_target
from ..training import free_gpu_memory, set_global_seed


def evaluate_one_charge(spec, charge_group, batch_size):
    data_paths = step02_paths(spec, charge_group)
    model_file = step05_paths(spec, charge_group)["model_file"]
    out_paths = step06_paths(spec, charge_group)
    require_file(data_paths["preprocessing"], "Run steps 01 and 02 first.")
    require_file(data_paths["split_test"], "Run steps 01 and 02 first.")
    require_file(model_file, "Run step 05 first, with this charge state in CHARGE_GROUPS (or remove it from CHARGE_GROUPS here).")
    ensure_directories(out_paths["summary"])
    target_name = peptdeep.validate_target(spec, load_preprocessing(data_paths["preprocessing"]))

    test_df = peptdeep.prepare_dataframe(
        pd.read_excel(data_paths["split_test"], engine="openpyxl"),
        str(data_paths["split_test"]),
        expected_charge=charge_group,
        spec=spec,
    )
    if test_df.empty:
        raise ValueError("The test split is empty after data cleaning.")

    print("AlphaPeptDeep evaluation configuration:", flush=True)
    print(f"  model: {spec.peptdeep_class}", flush=True)
    print(f"  device: {peptdeep.DEVICE}", flush=True)
    print(f"  target: {target_name}", flush=True)
    print(f"  charge group: {charge_group}", flush=True)
    print(f"  test source: {data_paths['split_test']}", flush=True)
    print(f"  model file: {model_file}", flush=True)
    print(f"  test rows: {len(test_df)}", flush=True)

    model = peptdeep.create_model(spec)
    model.load(str(model_file))
    pred_df = peptdeep.predict(model, test_df, spec, batch_size)

    predictions_df = peptdeep.prediction_table(pred_df, target_name, spec)
    summary_df = peptdeep.summary_table(predictions_df, charge_group, target_name, spec)
    predictions_df.to_excel(out_paths["predictions"], index=False)
    summary_df.to_excel(out_paths["summary"], index=False)

    print(summary_df.to_string(index=False), flush=True)
    print(f"Saved {out_paths['predictions']}", flush=True)
    print(f"Saved {out_paths['summary']}", flush=True)

    del model
    free_gpu_memory()
    return summary_df, predictions_df


def run(target, charge_groups, batch_size=64):
    set_global_seed(0)
    spec = get_target(target)
    charge_groups = normalize_charge_groups(charge_groups)
    summaries, predictions = [], []
    for charge_group in charge_groups:
        print(f"\n=== Evaluating {spec.peptdeep_class} for charge {charge_group}+ ===", flush=True)
        summary_df, predictions_df = evaluate_one_charge(spec, charge_group, batch_size)
        summaries.append(summary_df)
        predictions.append(predictions_df)

    combined = step06_paths(spec)
    combined_summary = pd.concat(summaries, ignore_index=True)
    combined_summary.to_excel(combined["summary"], index=False)
    pd.concat(predictions, ignore_index=True).to_excel(combined["predictions"], index=False)

    print(f"\n{spec.peptdeep_class} test-split summary (one row per charge state):", flush=True)
    print(combined_summary.to_string(index=False), flush=True)
    print(f"Saved {combined['summary']}", flush=True)
    print(f"Saved {combined['predictions']}", flush=True)
