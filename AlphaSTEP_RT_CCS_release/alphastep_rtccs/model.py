"""Neural network of the main model and batched inference.

The model is a Transformer / CNN / bidirectional-LSTM ensemble over a shared
learned residue embedding. Each branch is summarized by mean and attention
pooling; a gating network fuses the three branches, and seven sequence-level
physicochemical features are appended before the final regression head. The
model predicts the standardized target. The reported metrics and the relative-
error term of the loss are computed on the original target scale; the
SmoothL1 term of the loss is computed on the standardized scale.
"""

import math

# Import torch before scikit-learn to avoid DLL conflicts on Windows.
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.optim.lr_scheduler import ReduceLROnPlateau

import lightning.pytorch as pl
import numpy as np

from .config import MODEL_ARCHITECTURE, RMAE_LOSS_WEIGHT, SMOOTH_L1_LOSS_WEIGHT
from .sequences import AA_ALPHABET

# =============================================================================
# Residue properties used for the sequence-level summary features
# =============================================================================

# Kyte-Doolittle hydropathy index.
AA_HYDROPATHY = {
    "A": 1.8,
    "C": 2.5,
    "D": -3.5,
    "E": -3.5,
    "F": 2.8,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "K": -3.9,
    "L": 3.8,
    "M": 1.9,
    "N": -3.5,
    "P": -1.6,
    "Q": -3.5,
    "R": -4.5,
    "S": -0.8,
    "T": -0.7,
    "V": 4.2,
    "W": -0.9,
    "Y": -1.3,
}
HYDROPHOBIC_AA = set("AILMFWVY")
AROMATIC_AA = set("FWY")
CHARGED_AA = set("DEKRH")
POLAR_AA = set("STNQC")


# =============================================================================
# Network
# =============================================================================


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding added to the Transformer input."""

    def __init__(self, d_model, max_len=100):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("d_model must be even for this positional encoding.")
        encoding = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        )

        encoding[:, 0::2] = torch.sin(position * div_term)
        encoding[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("encoding", encoding.unsqueeze(0), persistent=False)

    def forward(self, x):
        return x + self.encoding[:, : x.size(1), :].to(x.device)


class MaskedAttentionPooling(nn.Module):
    """Attention-weighted average over the residue positions that are not padding."""

    def __init__(self, input_dim, dropout=0.0):
        super().__init__()
        hidden_dim = max(32, input_dim // 2)
        self.scorer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, values, padding_mask=None):
        scores = self.scorer(values).squeeze(-1)
        if padding_mask is not None:
            scores = scores.masked_fill(padding_mask, torch.finfo(values.dtype).min)

        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        if padding_mask is not None:
            valid_mask = (~padding_mask).unsqueeze(-1).type_as(values)
            weights = weights * valid_mask
            weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
        return torch.sum(values * weights, dim=1)


class EnsembleRegressor(pl.LightningModule):
    """Peptide-property regression model for one charge state.

    - fixed amino-acid alphabet for the one-hot input;
    - Transformer, CNN, and BiLSTM branches over a shared learned residue
      embedding (optionally plus projected ESM2 residue features);
    - mean + attention pooling for each branch and a gated branch fusion;
    - seven explicit sequence-summary features (length, hydropathy,
      hydrophobic/aromatic/charged/polar fractions);
    - training loss = RMAE_LOSS_WEIGHT * relative MAE on the original target
      scale + SMOOTH_L1_LOSS_WEIGHT * SmoothL1 on the standardized scale;
    - val_rmae drives the learning-rate scheduler, early stopping, and
      checkpoint selection.
    """

    def __init__(
        self,
        input_size,
        learning_rate,
        weight_decay,
        sequence_feature_size=None,
        trans_num_layers=2,
        trans_d_model=128,
        trans_nhead=8,
        trans_dim_feedforward=256,
        trans_dropout=0.15,
        residue_embedding_size=64,
        cnn_out_channels=64,
        cnn_sequence_size=100,
        kernel_size1=None,
        kernel_size2=(3, 1),
        lstm_hidden_size=128,
        lstm_num_layers=2,
        bidirectional=True,
        dense_hidden_size=192,
        dense_dropout=0.10,
        esm_feature_size=None,
        esm_dropout=0.10,
        loss_beta=0.5,
        rmae_loss_weight=0.8,
        smooth_l1_loss_weight=0.2,
        rmae_epsilon=1e-6,
        target_mean=0.0,
        target_std=1.0,
    ):
        super().__init__()
        if kernel_size1 is None:
            kernel_size1 = 3
        if isinstance(kernel_size1, tuple):
            kernel_size1 = int(kernel_size1[0])
        if isinstance(kernel_size2, tuple):
            kernel_size2 = int(kernel_size2[0])
        if sequence_feature_size is None:
            sequence_feature_size = residue_embedding_size

        self.save_hyperparameters()

        self.residue_embedding = nn.Sequential(
            nn.Linear(input_size, residue_embedding_size),
            nn.LayerNorm(residue_embedding_size),
            nn.GELU(),
            nn.Dropout(dense_dropout),
        )
        self.esm_projection = None
        if esm_feature_size is not None:
            self.esm_projection = nn.Sequential(
                nn.Linear(int(esm_feature_size), residue_embedding_size),
                nn.LayerNorm(residue_embedding_size),
                nn.GELU(),
                nn.Dropout(esm_dropout),
            )

        self.embedding = nn.Linear(residue_embedding_size, trans_d_model)
        self.position_encoding = PositionalEncoding(trans_d_model, max_len=cnn_sequence_size)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=trans_d_model,
            nhead=trans_nhead,
            dim_feedforward=trans_dim_feedforward,
            dropout=trans_dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=trans_num_layers,
        )

        self.cnn = nn.Sequential(
            nn.Conv1d(
                residue_embedding_size,
                cnn_out_channels,
                kernel_size=kernel_size1,
                padding=kernel_size1 // 2,
            ),
            nn.BatchNorm1d(cnn_out_channels),
            nn.GELU(),
            nn.Dropout(dense_dropout),
            nn.Conv1d(
                cnn_out_channels,
                cnn_out_channels // 2,
                kernel_size=kernel_size2,
                padding=kernel_size2 // 2,
            ),
            nn.BatchNorm1d(cnn_out_channels // 2),
            nn.GELU(),
        )

        self.lstm = nn.LSTM(
            residue_embedding_size,
            lstm_hidden_size,
            lstm_num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=0.10 if lstm_num_layers > 1 else 0.0,
        )

        cnn_feature_dim = cnn_out_channels // 2
        lstm_feature_dim = lstm_hidden_size * (2 if bidirectional else 1)

        self.transformer_pool = MaskedAttentionPooling(trans_d_model, dropout=trans_dropout)
        self.cnn_pool = MaskedAttentionPooling(cnn_feature_dim, dropout=dense_dropout)
        self.lstm_pool = MaskedAttentionPooling(lstm_feature_dim, dropout=dense_dropout)

        transformer_output_dim = trans_d_model * 2       # mean + attention
        cnn_output_dim = cnn_feature_dim * 2             # mean + attention
        lstm_output_dim = lstm_feature_dim * 2           # mean + attention
        sequence_summary_dim = 7

        self.transformer_projection = nn.Sequential(
            nn.LayerNorm(transformer_output_dim),
            nn.Linear(transformer_output_dim, dense_hidden_size),
            nn.GELU(),
            nn.Dropout(dense_dropout),
        )
        self.cnn_projection = nn.Sequential(
            nn.LayerNorm(cnn_output_dim),
            nn.Linear(cnn_output_dim, dense_hidden_size),
            nn.GELU(),
            nn.Dropout(dense_dropout),
        )
        self.lstm_projection = nn.Sequential(
            nn.LayerNorm(lstm_output_dim),
            nn.Linear(lstm_output_dim, dense_hidden_size),
            nn.GELU(),
            nn.Dropout(dense_dropout),
        )

        gate_input_dim = (
            transformer_output_dim
            + cnn_output_dim
            + lstm_output_dim
            + sequence_summary_dim
        )
        self.branch_gate = nn.Sequential(
            nn.Linear(gate_input_dim, dense_hidden_size),
            nn.GELU(),
            nn.Dropout(dense_dropout),
            nn.Linear(dense_hidden_size, 3),
        )

        combined_dim = dense_hidden_size * 4 + sequence_summary_dim

        self.fc = nn.Sequential(
            nn.LayerNorm(combined_dim),
            nn.Linear(combined_dim, dense_hidden_size),
            nn.GELU(),
            nn.Dropout(dense_dropout),
            nn.Linear(dense_hidden_size, 1),
        )

        def property_vector(values):
            return torch.tensor(
                [1.0 if aa in values else 0.0 for aa in AA_ALPHABET],
                dtype=torch.float32,
            ).view(1, 1, -1)

        hydropathy = torch.tensor(
            [AA_HYDROPATHY.get(aa, 0.0) for aa in AA_ALPHABET],
            dtype=torch.float32,
        ).view(1, 1, -1)
        self.register_buffer("aa_hydropathy", hydropathy, persistent=False)
        self.register_buffer("aa_hydrophobic", property_vector(HYDROPHOBIC_AA), persistent=False)
        self.register_buffer("aa_aromatic", property_vector(AROMATIC_AA), persistent=False)
        self.register_buffer("aa_charged", property_vector(CHARGED_AA), persistent=False)
        self.register_buffer("aa_polar", property_vector(POLAR_AA), persistent=False)

        self.rmae_epsilon = float(rmae_epsilon)
        self.smooth_l1_loss = nn.SmoothL1Loss(beta=loss_beta)

    @staticmethod
    def _masked_mean(values, padding_mask):
        if padding_mask is None:
            return values.mean(dim=1)
        valid_mask = (~padding_mask).unsqueeze(-1).type_as(values)
        return (values * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1.0)

    @staticmethod
    def _masked_sum(values, padding_mask):
        if padding_mask is None:
            return values.sum(dim=1)
        valid_mask = (~padding_mask).unsqueeze(-1).type_as(values)
        return (values * valid_mask).sum(dim=1)

    @staticmethod
    def _masked_max(values, padding_mask):
        if padding_mask is None:
            return values.amax(dim=1)
        valid_mask = (~padding_mask).unsqueeze(-1)
        masked_values = values.masked_fill(
            ~valid_mask,
            torch.finfo(values.dtype).min,
        )
        return masked_values.amax(dim=1)

    def _property_fraction(self, x_encoded, property_weights, lengths):
        counts = (x_encoded * property_weights.type_as(x_encoded)).sum(dim=-1, keepdim=True)
        return counts.sum(dim=1) / lengths

    def _sequence_summary_features(self, x_encoded, padding_mask):
        if padding_mask is None:
            valid_mask = (x_encoded[:, :, :1] < 0.5).type_as(x_encoded)
        else:
            valid_mask = (~padding_mask).unsqueeze(-1).type_as(x_encoded)

        residues = x_encoded * valid_mask
        lengths = valid_mask.sum(dim=1).clamp(min=1.0)
        max_length = float(self.hparams.cnn_sequence_size)

        hydropathy_by_position = (
            residues * self.aa_hydropathy.type_as(residues)
        ).sum(dim=-1, keepdim=True)
        hydropathy_sum = hydropathy_by_position.sum(dim=1)

        length_norm = lengths / max_length
        hydropathy_mean = hydropathy_sum / lengths / 5.0
        hydropathy_sum_norm = hydropathy_sum / max_length / 5.0
        hydrophobic_fraction = self._property_fraction(
            residues,
            self.aa_hydrophobic,
            lengths,
        )
        aromatic_fraction = self._property_fraction(residues, self.aa_aromatic, lengths)
        charged_fraction = self._property_fraction(residues, self.aa_charged, lengths)
        polar_fraction = self._property_fraction(residues, self.aa_polar, lengths)

        return torch.cat(
            (
                length_norm,
                hydropathy_mean,
                hydropathy_sum_norm,
                hydrophobic_fraction,
                aromatic_fraction,
                charged_fraction,
                polar_fraction,
            ),
            dim=1,
        )

    def forward(self, x_onehot, x_esm=None, padding_mask=None):
        if padding_mask is not None:
            valid_mask = (~padding_mask).unsqueeze(-1).type_as(x_onehot)
            x_onehot = x_onehot * valid_mask

        sequence_summary = self._sequence_summary_features(x_onehot, padding_mask)
        sequence_features = self.residue_embedding(x_onehot)
        if self.esm_projection is not None:
            if x_esm is None:
                raise ValueError("This model was initialized with esm_feature_size but x_esm is None.")
            sequence_features = sequence_features + self.esm_projection(x_esm)
        if padding_mask is not None:
            sequence_features = sequence_features * valid_mask.type_as(sequence_features)

        x_transformer = self.embedding(sequence_features)
        x_transformer = self.position_encoding(x_transformer)
        x_transformer = self.transformer_encoder(
            x_transformer,
            src_key_padding_mask=padding_mask,
        )
        x_transformer_mean = self._masked_mean(x_transformer, padding_mask)
        x_transformer_attn = self.transformer_pool(x_transformer, padding_mask)
        transformer_branch = torch.cat((x_transformer_mean, x_transformer_attn), dim=1)

        x_cnn = self.cnn(sequence_features.transpose(1, 2)).transpose(1, 2)
        x_cnn_mean = self._masked_mean(x_cnn, padding_mask)
        x_cnn_attn = self.cnn_pool(x_cnn, padding_mask)
        cnn_branch = torch.cat((x_cnn_mean, x_cnn_attn), dim=1)

        if padding_mask is None:
            output, _ = self.lstm(sequence_features)
        else:
            lengths = (~padding_mask).sum(dim=1).clamp(min=1).cpu()
            packed = pack_padded_sequence(
                sequence_features,
                lengths,
                batch_first=True,
                enforce_sorted=False,
            )
            packed_output, _ = self.lstm(packed)
            output, _ = pad_packed_sequence(
                packed_output,
                batch_first=True,
                total_length=sequence_features.size(1),
            )

        x_lstm_mean = self._masked_mean(output, padding_mask)
        x_lstm_attn = self.lstm_pool(output, padding_mask)
        lstm_branch = torch.cat((x_lstm_mean, x_lstm_attn), dim=1)

        transformer_projected = self.transformer_projection(transformer_branch)
        cnn_projected = self.cnn_projection(cnn_branch)
        lstm_projected = self.lstm_projection(lstm_branch)

        gate_input = torch.cat(
            (
                transformer_branch,
                cnn_branch,
                lstm_branch,
                sequence_summary,
            ),
            dim=1,
        )
        branch_weights = torch.softmax(self.branch_gate(gate_input), dim=1)
        fused_branch = torch.sum(
            torch.stack(
                (transformer_projected, cnn_projected, lstm_projected),
                dim=1,
            )
            * branch_weights.unsqueeze(-1),
            dim=1,
        )

        x_combined = torch.cat(
            (
                transformer_projected,
                cnn_projected,
                lstm_projected,
                fused_branch,
                sequence_summary,
            ),
            dim=1,
        )
        return self.fc(x_combined)

    def _to_original_target_scale(self, values):
        return values * self.hparams.target_std + self.hparams.target_mean

    def rmae_loss(self, outputs, y):
        outputs_original = self._to_original_target_scale(outputs)
        y_original = self._to_original_target_scale(y)
        abs_error = torch.abs(outputs_original - y_original)
        denominator = torch.abs(y_original).clamp(min=self.rmae_epsilon)
        return (abs_error / denominator).mean()

    def training_loss(self, outputs, y):
        rmae = self.rmae_loss(outputs, y)
        smooth_l1 = self.smooth_l1_loss(outputs, y)
        return (
            self.hparams.rmae_loss_weight * rmae
            + self.hparams.smooth_l1_loss_weight * smooth_l1
        )

    def _batch_outputs(self, batch):
        if isinstance(batch, dict):
            x_onehot = batch["x_onehot"]
            x_esm = batch.get("x_esm")
            y = batch["y"]
            padding_mask = batch.get("padding_mask")
        elif len(batch) == 4:
            x_onehot, x_esm, y, padding_mask = batch
        elif len(batch) == 3:
            x_onehot, y, padding_mask = batch
            x_esm = None
        else:
            x_onehot, y = batch
            x_esm = None
            padding_mask = None
        y = y.view(-1, 1)
        outputs = self(x_onehot, x_esm, padding_mask)
        return outputs, y

    def _original_scale_metrics(self, outputs, y):
        outputs_original = self._to_original_target_scale(outputs)
        y_original = self._to_original_target_scale(y)

        abs_error = torch.abs(outputs_original - y_original)
        avg_mae = abs_error.mean()
        rmse = torch.sqrt(torch.mean((outputs_original - y_original) ** 2))
        relative_mae = (abs_error / torch.abs(y_original).clamp(min=self.rmae_epsilon)).mean()

        total_variance = torch.sum((y_original - torch.mean(y_original)) ** 2)
        residual_variance = torch.sum((outputs_original - y_original) ** 2)
        r2 = 1 - residual_variance / total_variance.clamp(min=1e-12)

        return avg_mae, rmse, relative_mae, r2, outputs_original, y_original

    def _shared_step(self, batch, metric_prefix):
        outputs, y = self._batch_outputs(batch)
        loss = self.training_loss(outputs, y)
        avg_mae, rmse, relative_mae, r2, outputs_original, y_original = (
            self._original_scale_metrics(outputs, y)
        )

        batch_size = y.size(0)
        self.log(f"{metric_prefix}_loss", loss, prog_bar=False, batch_size=batch_size)
        self.log(f"{metric_prefix}_mae", avg_mae, prog_bar=False, batch_size=batch_size)
        self.log(f"{metric_prefix}_rmse", rmse, prog_bar=False, batch_size=batch_size)
        self.log(f"{metric_prefix}_rmae", relative_mae, prog_bar=False, batch_size=batch_size)
        self.log(f"{metric_prefix}_r2", r2, prog_bar=False, batch_size=batch_size)
        if metric_prefix == "train":
            self.train_preds.append(outputs_original.detach().cpu())
            self.train_targets.append(y_original.detach().cpu())
        return loss

    def on_train_epoch_start(self):
        self.train_preds = []
        self.train_targets = []

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def on_train_epoch_end(self):
        if not self.train_preds:
            return

        preds = torch.cat(self.train_preds)
        targets = torch.cat(self.train_targets)

        abs_error = torch.abs(preds - targets)
        train_mae = abs_error.mean()
        train_rmse = torch.sqrt(torch.mean((preds - targets) ** 2))
        train_rmae = (abs_error / torch.abs(targets).clamp(min=self.rmae_epsilon)).mean()
        train_loss = train_rmae

        total_variance = torch.sum((targets - torch.mean(targets)) ** 2)
        residual_variance = torch.sum((preds - targets) ** 2)
        train_r2 = 1 - residual_variance / total_variance.clamp(min=1e-12)

        self.log("train_epoch_loss", train_loss, prog_bar=False)
        self.log("train_epoch_mae", train_mae, prog_bar=False)
        self.log("train_epoch_rmse", train_rmse, prog_bar=False)
        self.log("train_epoch_rmae", train_rmae, prog_bar=False)
        self.log("train_epoch_r2", train_r2, prog_bar=False)

    def on_validation_epoch_start(self):
        self.val_preds = []
        self.val_targets = []

    def validation_step(self, batch, batch_idx):
        outputs, y = self._batch_outputs(batch)
        _, _, _, _, outputs_original, y_original = self._original_scale_metrics(outputs, y)

        self.val_preds.append(outputs_original.detach().cpu())
        self.val_targets.append(y_original.detach().cpu())

    def on_validation_epoch_end(self):
        preds = torch.cat(self.val_preds)
        targets = torch.cat(self.val_targets)

        abs_error = torch.abs(preds - targets)
        val_mae = abs_error.mean()
        val_rmse = torch.sqrt(torch.mean((preds - targets) ** 2))
        val_rmae = (abs_error / torch.abs(targets).clamp(min=self.rmae_epsilon)).mean()
        val_loss = val_rmae

        total_variance = torch.sum((targets - torch.mean(targets)) ** 2)
        residual_variance = torch.sum((preds - targets) ** 2)
        val_r2 = 1 - residual_variance / total_variance.clamp(min=1e-12)

        self.log("val_loss", val_loss, prog_bar=False)
        self.log("val_mae", val_mae, prog_bar=False)
        self.log("val_rmse", val_rmse, prog_bar=False)
        self.log("val_rmae", val_rmae, prog_bar=False)
        self.log("val_r2", val_r2, prog_bar=False)

    def test_step(self, batch, batch_idx):
        outputs, y = self._batch_outputs(batch)
        loss = self.training_loss(outputs, y)
        _, _, _, _, outputs_original, y_original = self._original_scale_metrics(outputs, y)

        self.log("test_loss", loss, prog_bar=False, batch_size=y.size(0))
        self.test_preds.append(outputs_original.detach().cpu())
        self.test_targets.append(y_original.detach().cpu())

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=12,
            min_lr=1e-6,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_rmae",
            },
        }

    def on_test_epoch_start(self):
        self.test_preds = []
        self.test_targets = []

    def on_test_epoch_end(self):
        self.test_preds = torch.cat(self.test_preds)
        self.test_targets = torch.cat(self.test_targets)
        abs_error = torch.abs(self.test_preds - self.test_targets)
        test_mae = abs_error.mean()
        test_rmse = torch.sqrt(torch.mean((self.test_preds - self.test_targets) ** 2))
        test_rmae = (abs_error / torch.abs(self.test_targets).clamp(min=self.rmae_epsilon)).mean()

        total_variance = torch.sum((self.test_targets - torch.mean(self.test_targets)) ** 2)
        residual_variance = torch.sum((self.test_preds - self.test_targets) ** 2)
        test_r2 = 1 - residual_variance / total_variance.clamp(min=1e-12)

        self.log("test_mae", test_mae, prog_bar=False)
        self.log("test_rmse", test_rmse, prog_bar=False)
        self.log("test_rmae", test_rmae, prog_bar=False)
        self.log("test_r2", test_r2, prog_bar=False)


# =============================================================================
# Construction and inference
# =============================================================================


def build_regressor(
    input_size,
    max_length,
    preprocessing,
    learning_rate,
    weight_decay,
    esm_feature_size=None,
    esm_dropout=0.10,
):
    """Create an untrained EnsembleRegressor with the shared architecture of config.py.

    ``preprocessing`` is the metadata of step 02; its target mean and standard
    deviation are stored in the model so that losses and metrics can be
    computed on the original target scale.
    """
    return EnsembleRegressor(
        input_size=input_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        esm_feature_size=esm_feature_size,
        esm_dropout=esm_dropout,
        cnn_sequence_size=max_length,
        rmae_loss_weight=RMAE_LOSS_WEIGHT,
        smooth_l1_loss_weight=SMOOTH_L1_LOSS_WEIGHT,
        target_mean=preprocessing["target_mean"],
        target_std=preprocessing["target_std"],
        **MODEL_ARCHITECTURE,
    )


def load_regressor(checkpoint_path, device):
    """Load a trained EnsembleRegressor checkpoint onto ``device`` in evaluation mode."""
    model = EnsembleRegressor.load_from_checkpoint(str(checkpoint_path), map_location=device)
    model.to(device)
    model.eval()
    return model


def predict_in_batches(model, x_seq, x_esm=None, padding_mask=None, batch_size=2048, progress=None):
    """Predict the standardized target for encoded sequences, ``batch_size`` rows at a time."""
    model.eval()
    predictions = []
    device = next(model.parameters()).device
    batch_starts = range(0, len(x_seq), batch_size)
    if progress is not None:
        batch_starts = progress(batch_starts)

    for i in batch_starts:
        batch_seq = torch.from_numpy(x_seq[i : i + batch_size]).float().to(device)
        batch_esm = None
        if x_esm is not None:
            batch_esm = torch.from_numpy(x_esm[i : i + batch_size]).float().to(device)
        batch_mask = None
        if padding_mask is not None:
            batch_mask = torch.from_numpy(padding_mask[i : i + batch_size]).bool().to(device)
        with torch.no_grad():
            y_hat = model(batch_seq, batch_esm, batch_mask)
        predictions.extend(y_hat.cpu().numpy())

    return np.array(predictions).flatten()
