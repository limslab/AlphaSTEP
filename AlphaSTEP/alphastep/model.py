"""Neural network classifier and batched inference helpers.

The classifier combines a Transformer, a CNN, and a bidirectional LSTM branch
over one-hot encoded residues, fuses them with a learned gate, and appends
seven global sequence descriptors. It outputs one logit per peptide;
sigmoid(logit) is the probability of the D class (label mapping 0=L, 1=D).
"""

import math
from pathlib import Path

# Import torch before scikit-learn to avoid DLL conflicts on Windows.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.optim.lr_scheduler import ReduceLROnPlateau

import lightning.pytorch as pl
import numpy as np

from .config import MODEL_ARCHITECTURE
from .sequences import AA_ALPHABET

# =============================================================================
# Residue properties used for the global sequence descriptors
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
# Network modules
# =============================================================================


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding added to the residue embeddings."""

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
    """Attention-weighted average over sequence positions that ignores padding."""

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


class EnsembleClassifier(pl.LightningModule):
    """Binary L/D peptide classifier (Transformer + CNN + BiLSTM branches).

    The model returns one logit per peptide. Label mapping is 0=L peptide,
    1=D peptide. Use sigmoid(logit) as the D-peptide probability. Training
    and validation metrics are weighted with ``pos_weight`` for the D class.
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
        pos_weight=None,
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

        pos_weight_tensor = None
        if pos_weight is not None:
            pos_weight_tensor = torch.tensor(float(pos_weight), dtype=torch.float32)
        self.register_buffer("pos_weight", pos_weight_tensor, persistent=False)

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

        # cuDNN RNN can crash at process shutdown on this Windows + CUDA 13 stack.
        # Keep the rest of the model on GPU/cuDNN, but use the native LSTM path.
        with torch.backends.cudnn.flags(enabled=False):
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

    def training_loss(self, outputs, y):
        pos_weight = None if self.pos_weight is None else self.pos_weight.to(outputs.device)
        return F.binary_cross_entropy_with_logits(
            outputs,
            y,
            pos_weight=pos_weight,
        )

    def _metric_sample_weights(self, y):
        if self.pos_weight is None:
            return torch.ones_like(y)
        pos_weight = self.pos_weight.to(y.device).type_as(y)
        return torch.where(y == 1, pos_weight, torch.ones_like(y))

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

    def _classification_metrics(self, outputs, y):
        probabilities = torch.sigmoid(outputs)
        predictions = (probabilities >= 0.5).to(y.dtype)
        weights = self._metric_sample_weights(y)

        tp = (weights * ((predictions == 1) & (y == 1)).to(weights.dtype)).sum()
        tn = (weights * ((predictions == 0) & (y == 0)).to(weights.dtype)).sum()
        fp = (weights * ((predictions == 1) & (y == 0)).to(weights.dtype)).sum()
        fn = (weights * ((predictions == 0) & (y == 1)).to(weights.dtype)).sum()
        total = (tp + tn + fp + fn).clamp(min=1.0)

        accuracy = (tp + tn) / total
        precision = tp / (tp + fp).clamp(min=1.0)
        recall = tp / (tp + fn).clamp(min=1.0)
        f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
        return accuracy, precision, recall, f1, probabilities, predictions

    def _shared_step(self, batch, metric_prefix):
        outputs, y = self._batch_outputs(batch)
        loss = self.training_loss(outputs, y)
        accuracy, precision, recall, f1, probabilities, _ = self._classification_metrics(outputs, y)

        batch_size = y.size(0)
        self.log(f"{metric_prefix}_loss", loss, prog_bar=False, batch_size=batch_size)
        self.log(f"{metric_prefix}_weighted_accuracy", accuracy, prog_bar=False, batch_size=batch_size)
        self.log(f"{metric_prefix}_weighted_precision", precision, prog_bar=False, batch_size=batch_size)
        self.log(f"{metric_prefix}_weighted_recall", recall, prog_bar=False, batch_size=batch_size)
        self.log(f"{metric_prefix}_weighted_f1", f1, prog_bar=False, batch_size=batch_size)
        if metric_prefix == "train":
            self.train_logits.append(outputs.detach().cpu())
            self.train_targets.append(y.detach().cpu())
        return loss

    def on_train_epoch_start(self):
        self.train_logits = []
        self.train_targets = []

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def on_train_epoch_end(self):
        if not self.train_logits:
            return

        logits = torch.cat(self.train_logits)
        targets = torch.cat(self.train_targets)

        train_loss = self.training_loss(logits, targets)
        train_accuracy, train_precision, train_recall, train_f1, _, _ = (
            self._classification_metrics(logits, targets)
        )

        self.log("train_epoch_loss", train_loss, prog_bar=False)
        self.log("train_epoch_weighted_accuracy", train_accuracy, prog_bar=False)
        self.log("train_epoch_weighted_precision", train_precision, prog_bar=False)
        self.log("train_epoch_weighted_recall", train_recall, prog_bar=False)
        self.log("train_epoch_weighted_f1", train_f1, prog_bar=False)

    def on_validation_epoch_start(self):
        self.val_logits = []
        self.val_targets = []

    def validation_step(self, batch, batch_idx):
        outputs, y = self._batch_outputs(batch)
        self.val_logits.append(outputs.detach().cpu())
        self.val_targets.append(y.detach().cpu())

    def on_validation_epoch_end(self):
        if not self.val_logits:
            return

        logits = torch.cat(self.val_logits)
        targets = torch.cat(self.val_targets)

        val_loss = self.training_loss(logits, targets)
        val_accuracy, val_precision, val_recall, val_f1, _, _ = (
            self._classification_metrics(logits, targets)
        )

        self.log("val_loss", val_loss, prog_bar=False)
        self.log("val_weighted_accuracy", val_accuracy, prog_bar=False)
        self.log("val_weighted_precision", val_precision, prog_bar=False)
        self.log("val_weighted_recall", val_recall, prog_bar=False)
        self.log("val_weighted_f1", val_f1, prog_bar=False)

    def test_step(self, batch, batch_idx):
        outputs, y = self._batch_outputs(batch)
        loss = self.training_loss(outputs, y)

        self.log("test_loss", loss, prog_bar=False, batch_size=y.size(0))
        self.test_logits.append(outputs.detach().cpu())
        self.test_targets.append(y.detach().cpu())

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=12,
            min_lr=1e-6,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_weighted_f1",
            },
        }

    def on_test_epoch_start(self):
        self.test_logits = []
        self.test_targets = []

    def on_test_epoch_end(self):
        if not self.test_logits:
            return

        logits = torch.cat(self.test_logits)
        targets = torch.cat(self.test_targets)
        test_accuracy, test_precision, test_recall, test_f1, _, _ = (
            self._classification_metrics(logits, targets)
        )

        self.log("test_weighted_accuracy", test_accuracy, prog_bar=False)
        self.log("test_weighted_precision", test_precision, prog_bar=False)
        self.log("test_weighted_recall", test_recall, prog_bar=False)
        self.log("test_weighted_f1", test_f1, prog_bar=False)


# =============================================================================
# Construction and inference helpers
# =============================================================================


def build_classifier(input_size, max_length, pos_weight, learning_rate, weight_decay):
    """Create an :class:`EnsembleClassifier` with the shared architecture in config.py."""
    return EnsembleClassifier(
        input_size=input_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        cnn_sequence_size=max_length,
        pos_weight=pos_weight,
        **MODEL_ARCHITECTURE,
    )


def predict_in_batches(model, x_seq, padding_mask=None, batch_size=4096, progress=None, x_esm=None):
    """Return the flattened logits of ``model`` for encoded sequences ``x_seq``.

    ``x_esm`` (optional) holds per-residue ESM2 features for models built with
    ``esm_feature_size`` (steps 07_2/08_2).
    """
    model.eval()
    predictions = []
    device = next(model.parameters()).device
    batch_starts = range(0, len(x_seq), batch_size)
    if progress is not None:
        batch_starts = progress(batch_starts)

    for i in batch_starts:
        batch_seq = torch.from_numpy(x_seq[i : i + batch_size]).float().to(device)
        batch_mask = None
        if padding_mask is not None:
            batch_mask = torch.from_numpy(padding_mask[i : i + batch_size]).bool().to(device)
        batch_esm = None
        if x_esm is not None:
            batch_esm = torch.from_numpy(np.asarray(x_esm[i : i + batch_size], dtype=np.float32)).to(device)
        with torch.no_grad():
            y_hat = model(batch_seq, batch_esm, batch_mask)
        predictions.extend(y_hat.cpu().numpy())

    return np.array(predictions).flatten()


def latest_checkpoint(checkpoint_dir):
    """Return the most recently modified .ckpt file below ``checkpoint_dir``."""
    checkpoint_paths = sorted(
        Path(checkpoint_dir).rglob("*.ckpt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not checkpoint_paths:
        raise FileNotFoundError(
            f"No checkpoint found under {checkpoint_dir}. Run the corresponding training step first."
        )
    return str(checkpoint_paths[0])


def read_best_checkpoint(checkpoint_dir, best_checkpoint_file):
    """Return the checkpoint recorded in ``best_checkpoint_file``.

    Falls back to the newest checkpoint in ``checkpoint_dir`` if the record
    is missing or points to a file that no longer exists.
    """
    path = Path(best_checkpoint_file)
    if path.exists():
        checkpoint = path.read_text(encoding="utf-8-sig").strip()
        if checkpoint and Path(checkpoint).exists():
            return checkpoint
    print(
        f"WARNING: {best_checkpoint_file} is missing or invalid; "
        f"using the newest checkpoint in {checkpoint_dir}.",
        flush=True,
    )
    return latest_checkpoint(checkpoint_dir)
