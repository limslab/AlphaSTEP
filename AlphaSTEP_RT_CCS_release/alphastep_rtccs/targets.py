"""Definitions of the four prediction pipelines: RT_D, RT_L, CCS_D, and CCS_L.

All four pipelines run the same code; everything that differs between them is
collected in the ``TargetSpec`` objects below.
"""

from dataclasses import dataclass
from pathlib import Path

from .config import REPO_ROOT


@dataclass(frozen=True)
class TargetSpec:
    key: str                          # "rt_d", "rt_l", "ccs_d", or "ccs_l"
    directory: str                    # pipeline directory below the repository root
    display_name: str                 # used in console messages
    source_column: str                # target column of the raw input table
    target_name: str                  # standardized target name used in all outputs
    target_name_keys: tuple           # accepted normalized names of the target (validation)
    prediction_column: str            # prediction column written by step 10
    raw_data_file: str                # default raw input table in <directory>/data/
    peptdeep_module: str              # AlphaPeptDeep module of the baseline model
    peptdeep_class: str               # AlphaPeptDeep model class
    peptdeep_value_column: str        # target column name required by AlphaPeptDeep
    peptdeep_prediction_column: str   # prediction column name written by AlphaPeptDeep
    peptdeep_min_pred_value: float    # lower bound applied by AlphaPeptDeep to predictions
    peptdeep_column_aliases: tuple    # accepted target column names in the split files
    require_positive_target: bool     # reject non-positive target values (CCS only)

    @property
    def root(self):
        """Pipeline directory, e.g. <repository>/RT_D."""
        return REPO_ROOT / self.directory

    @property
    def data_dir(self):
        return self.root / "data"

    @property
    def intermediate_dir(self):
        return self.root / "intermediate_files"

    @property
    def output_dir(self):
        return self.root / "outputs"

    def resolve(self, path):
        """Resolve a relative path against the pipeline directory."""
        path = Path(path)
        return path if path.is_absolute() else self.root / path


def _rt_spec(key, directory, display_name, raw_data_file):
    return TargetSpec(
        key=key,
        directory=directory,
        display_name=display_name,
        source_column="Retention time",
        target_name="RetentionTime",
        target_name_keys=("retentiontime", "rt", "irt"),
        prediction_column="RetentionTime_Prediction",
        raw_data_file=raw_data_file,
        peptdeep_module="peptdeep.model.rt",
        peptdeep_class="AlphaRTModel",
        peptdeep_value_column="rt_norm",
        peptdeep_prediction_column="rt_pred",
        peptdeep_min_pred_value=-1e9,
        peptdeep_column_aliases=(
            "retention time",
            "retention_time",
            "retentiontime",
            "rt",
            "irt",
            "rt_norm",
            "y",
        ),
        require_positive_target=False,
    )


def _ccs_spec(key, directory, display_name, raw_data_file):
    return TargetSpec(
        key=key,
        directory=directory,
        display_name=display_name,
        source_column="CCS",
        target_name="CCS",
        target_name_keys=("ccs",),
        prediction_column="CCS_Prediction",
        raw_data_file=raw_data_file,
        peptdeep_module="peptdeep.model.ccs",
        peptdeep_class="AlphaCCSModel",
        peptdeep_value_column="ccs",
        peptdeep_prediction_column="ccs_pred",
        peptdeep_min_pred_value=0.0,
        peptdeep_column_aliases=(
            "ccs",
            "collision_cross_section",
            "collision cross section",
            "collisioncrosssection",
            "collisional_cross_section",
            "collisional cross section",
            "collisionalcrosssection",
            "y",
        ),
        require_positive_target=True,
    )


RT_D = _rt_spec("rt_d", "RT_D", "D-peptide retention time", "D_peptides.xlsx")
RT_L = _rt_spec("rt_l", "RT_L", "L-peptide retention time", "L_peptides.xlsx")
CCS_D = _ccs_spec("ccs_d", "CCS_D", "D-peptide CCS", "D_peptides.xlsx")
CCS_L = _ccs_spec("ccs_l", "CCS_L", "L-peptide CCS", "L_peptides.xlsx")

TARGETS = {
    "rt_d": RT_D,
    "rt_l": RT_L,
    "ccs_d": CCS_D,
    "ccs_l": CCS_L,
}


def get_target(key):
    """Return the TargetSpec for 'rt_d', 'rt_l', 'ccs_d', or 'ccs_l'."""
    try:
        return TARGETS[str(key).strip().lower()]
    except KeyError:
        valid = ", ".join(repr(k) for k in TARGETS)
        raise ValueError(f"Unknown target {key!r}; use one of {valid}.") from None
