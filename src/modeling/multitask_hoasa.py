"""
Joint 10-Aspect Multi-Task IndoBERT with Per-Aspect AIC and Anchor-Preserving Calibration.

Combines:
1. Shared-encoder 10-head multi-task IndoBERT across all HoASA hotel aspects
   (ac, air_panas, bau, general, kebersihan, linen, service, sunrise_meal, tv, wifi).
2. Per-aspect Automated Imbalance Calibration (AIC) with aspect-specific logit shifts,
   log-priors, valid-class masking, and adaptive label smoothing.
3. Anchor-Preserving Probability Fusion blending the AIC-calibrated multi-task model
   with a standard ERM multi-task anchor model using validation-tuned weights.
"""

from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np
import pandas as pd

from src.modeling.calibrator import AutoImbalanceCalibrator

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


ASPECT_LABELS: List[str] = ["neg", "neut", "pos", "neg_pos"]
LABEL_TO_ID: Dict[str, int] = {lbl: idx for idx, lbl in enumerate(ASPECT_LABELS)}


def _macro_f1_single(y_true: np.ndarray, y_pred: np.ndarray, valid_classes: Optional[List[int]] = None) -> Tuple[float, float, Dict[int, float]]:
    """Computes unweighted Macro-F1, Accuracy, and per-class F1 over valid classes."""
    classes = valid_classes if valid_classes is not None else sorted(list(set(y_true.tolist())))
    per_class: Dict[int, float] = {}
    for c in classes:
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        denom = 2 * tp + fp + fn
        per_class[c] = (2.0 * tp / denom) if denom > 0 else 0.0
    macro = float(np.mean(list(per_class.values()))) if per_class else 0.0
    acc = float((y_true == y_pred).mean()) if len(y_true) > 0 else 0.0
    return macro, acc, per_class


def oversample_multitask_tails(
    train_df: pd.DataFrame,
    aspect_cols: List[str],
    target_count: int = 80,
    max_repeat: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Oversamples training reviews containing sparse polarity tails (neg/pos) across aspects."""
    if target_count <= 0 or len(train_df) == 0:
        return train_df

    focus_labels = {"neg", "pos"}
    label_counts: Dict[Tuple[str, str], int] = {}
    for asp in aspect_cols:
        vc = train_df[asp].astype(str).value_counts().to_dict()
        for lbl, cnt in vc.items():
            if lbl in focus_labels and 0 < int(cnt) < target_count:
                label_counts[(asp, lbl)] = int(cnt)

    if not label_counts:
        return train_df

    repeat_factors = np.ones(len(train_df), dtype=np.int64)
    for row_idx, (_, row) in enumerate(train_df.iterrows()):
        max_need = 1
        for asp in aspect_cols:
            lbl = str(row[asp])
            cnt = label_counts.get((asp, lbl))
            if cnt is not None:
                need = min(max_repeat, math.ceil(target_count / float(cnt)))
                if need > max_need:
                    max_need = need
        repeat_factors[row_idx] = max_need

    expanded_indices = np.repeat(np.arange(len(train_df)), repeat_factors)
    rng = np.random.default_rng(seed)
    rng.shuffle(expanded_indices)
    out_df = train_df.iloc[expanded_indices].reset_index(drop=True)
    print(
        f"  [HOASA-TAIL-OVERSAMPLE] {len(train_df)} -> {len(out_df)} train rows "
        f"(target_count={target_count}, max_repeat={max_repeat}, "
        f"sparse_tails={len(label_counts)})"
    )
    return out_df


def compute_multitask_metrics(
    y_true_dict: Dict[str, np.ndarray],
    probs_dict: Dict[str, np.ndarray],
    aspect_cols: List[str],
) -> Dict[str, Any]:
    """Computes Wilie et al. 10-aspect mean Macro-F1 alongside per-aspect and general breakdowns."""
    per_aspect: Dict[str, Dict[str, Any]] = {}
    f1_list: List[float] = []
    acc_list: List[float] = []
    for asp in aspect_cols:
        yt = y_true_dict[asp]
        yp = probs_dict[asp].argmax(axis=1)
        present = sorted(list(set(yt.tolist())))
        macro, acc, pc = _macro_f1_single(yt, yp, valid_classes=present)
        per_aspect[asp] = {"macro_f1": macro, "accuracy": acc, "per_class_f1": pc}
        f1_list.append(macro)
        acc_list.append(acc)

    all_true = np.concatenate([y_true_dict[asp] for asp in aspect_cols], axis=0)
    all_pred = np.concatenate([probs_dict[asp].argmax(axis=1) for asp in aspect_cols], axis=0)
    pooled_present = sorted(list(set(all_true.tolist())))
    pooled_macro, pooled_acc, pooled_pc = _macro_f1_single(all_true, all_pred, valid_classes=pooled_present)

    return {
        "joint_10aspect_macro_f1": float(np.mean(f1_list)),
        "joint_10aspect_accuracy": float(np.mean(acc_list)),
        "pooled_macro_f1": pooled_macro,
        "pooled_accuracy": pooled_acc,
        "pooled_per_class_f1": pooled_pc,
        "general_macro_f1": per_aspect["general"]["macro_f1"] if "general" in per_aspect else None,
        "general_per_class_f1": per_aspect["general"]["per_class_f1"] if "general" in per_aspect else None,
        "per_aspect": per_aspect,
    }


class AnchorPreservingCalibrator:
    """Method 1: Per-aspect anchor-preserving fusion between AIC and ERM probabilities."""

    @staticmethod
    def tune_weights_on_val(
        probs_aic_val: Dict[str, np.ndarray],
        probs_erm_val: Dict[str, np.ndarray],
        y_val_dict: Dict[str, np.ndarray],
        aspect_cols: List[str],
        grid: Optional[List[float]] = None,
    ) -> Dict[str, float]:
        """Selects validation-optimal anchor weight w_a in P = (1 - w_a) * P_aic + w_a * P_erm."""
        candidates = grid if grid is not None else [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        best_weights: Dict[str, float] = {}
        for asp in aspect_cols:
            yt = y_val_dict[asp]
            present = sorted(list(set(yt.tolist())))
            best_w = 0.0
            best_f1 = -1.0
            for w in candidates:
                blended = (1.0 - w) * probs_aic_val[asp] + w * probs_erm_val[asp]
                f1, _, _ = _macro_f1_single(yt, blended.argmax(axis=1), valid_classes=present)
                if f1 > best_f1 + 1e-9:
                    best_f1 = f1
                    best_w = float(w)
            best_weights[asp] = best_w
        return best_weights

    @staticmethod
    def blend(
        probs_aic: Dict[str, np.ndarray],
        probs_erm: Dict[str, np.ndarray],
        weights: Dict[str, float],
    ) -> Dict[str, np.ndarray]:
        """Applies per-aspect anchor-preserving probability fusion."""
        out: Dict[str, np.ndarray] = {}
        for asp, p_aic in probs_aic.items():
            w = weights.get(asp, 0.0)
            out[asp] = (1.0 - w) * p_aic + w * probs_erm[asp]
        return out


if TORCH_AVAILABLE:
    class _HoASAMultiTaskDataset(Dataset):
        def __init__(self, texts: List[str], labels_mat: np.ndarray, tokenizer, max_len: int = 128):
            self.encodings = tokenizer(
                texts,
                truncation=True,
                padding="max_length",
                max_length=max_len,
                return_tensors="pt",
            )
            self.labels = torch.tensor(labels_mat, dtype=torch.long)

        def __len__(self) -> int:
            return self.labels.size(0)

        def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
            return {
                "input_ids": self.encodings["input_ids"][idx],
                "attention_mask": self.encodings["attention_mask"][idx],
                "labels": self.labels[idx],
            }

    class MultiTaskHoASAIndoBERT(nn.Module):
        """Shared IndoBERT encoder with 10 aspect-specific classification heads."""

        def __init__(
            self,
            model_name: str = "indobenchmark/indobert-base-p1",
            num_aspects: int = 10,
            num_classes: int = 4,
            dropout: float = 0.1,
        ):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(model_name)
            hidden_size = self.encoder.config.hidden_size
            self.dropout = nn.Dropout(dropout)
            self.heads = nn.ModuleList([nn.Linear(hidden_size, num_classes) for _ in range(num_aspects)])

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> List[torch.Tensor]:
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            cls_repr = self.dropout(outputs.last_hidden_state[:, 0])
            return [head(cls_repr) for head in self.heads]

    class MultiTaskHoASALoss(nn.Module):
        """Per-aspect Logit-Adjusted Cross-Entropy loss with valid-class masking."""

        def __init__(
            self,
            aic_per_aspect: Dict[str, Dict[str, Any]],
            aspect_cols: List[str],
            use_aic: bool = True,
        ):
            super().__init__()
            self.aspect_cols = aspect_cols
            self.use_aic = use_aic
            self.taus = [float(aic_per_aspect[a]["logit_adj_tau"]) if use_aic else 0.0 for a in aspect_cols]
            self.label_smoothings = [float(aic_per_aspect[a]["label_smoothing"]) if use_aic else 0.0 for a in aspect_cols]

            log_priors = []
            valid_masks = []
            for a in aspect_cols:
                priors = np.asarray(aic_per_aspect[a]["priors"], dtype=np.float32)
                log_priors.append(np.log(np.clip(priors, 1e-8, 1.0)))
                valid_masks.append(np.asarray(aic_per_aspect[a]["valid_mask"], dtype=bool))

            self.register_buffer("log_priors", torch.tensor(np.stack(log_priors), dtype=torch.float32))
            self.register_buffer("valid_masks", torch.tensor(np.stack(valid_masks), dtype=torch.bool))

        def forward(self, logits_list: List[torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
            total_loss = logits_list[0].new_tensor(0.0)
            for idx, logits in enumerate(logits_list):
                mask = self.valid_masks[idx]
                masked_logits = logits.masked_fill(~mask.unsqueeze(0), -1e9)
                if self.use_aic and self.taus[idx] > 0.0:
                    masked_logits = masked_logits + self.taus[idx] * self.log_priors[idx].unsqueeze(0)
                loss_a = F.cross_entropy(
                    masked_logits,
                    targets[:, idx],
                    label_smoothing=self.label_smoothings[idx],
                )
                total_loss = total_loss + loss_a
            return total_loss / float(len(logits_list))

    class MultiTaskHoASATrainer:
        """Trains Joint 10-Aspect IndoBERT + Per-Aspect AIC + Anchor-Preserving Calibration."""

        def __init__(
            self,
            model_name: str = "indobenchmark/indobert-base-p1",
            max_len: int = 128,
            batch_size: int = 16,
            lr: float = 4e-5,
            epochs: int = 25,
            weight_decay: float = 0.01,
            tail_target_count: int = 80,
            max_tail_repeat: int = 5,
            seed: int = 42,
            device: Optional[str] = None,
        ):
            self.model_name = model_name
            self.max_len = max_len
            self.batch_size = batch_size
            self.lr = lr
            self.epochs = epochs
            self.weight_decay = weight_decay
            self.tail_target_count = tail_target_count
            self.max_tail_repeat = max_tail_repeat
            self.seed = seed
            self.device_ids: Optional[List[int]] = None
            if device is None or device == "auto":
                if torch.cuda.is_available():
                    self.device = torch.device("cuda:0")
                    n_gpus = torch.cuda.device_count()
                    if n_gpus > 1:
                        self.device_ids = list(range(n_gpus))
                elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                    self.device = torch.device("mps")
                else:
                    self.device = torch.device("cpu")
            elif isinstance(device, str) and "," in device:
                ids = [int(x.replace("cuda:", "").strip()) for x in device.split(",") if x.strip()]
                self.device = torch.device(f"cuda:{ids[0]}")
                if len(ids) > 1:
                    self.device_ids = ids
            else:
                self.device = torch.device(device)
            self.num_gpus = len(self.device_ids) if self.device_ids else (1 if self.device.type == "cuda" else 0)

        @staticmethod
        def _extract_labels(df, aspect_cols: List[str]) -> np.ndarray:
            mat = np.zeros((len(df), len(aspect_cols)), dtype=np.int64)
            for j, asp in enumerate(aspect_cols):
                mat[:, j] = [LABEL_TO_ID[str(v)] for v in df[asp]]
            return mat

        @staticmethod
        def _logits_to_probs(
            logits_dict: Dict[str, np.ndarray],
            aic_per_aspect: Dict[str, Dict[str, Any]],
            aspect_cols: List[str],
            eval_taus: Optional[Dict[str, float]] = None,
        ) -> Dict[str, np.ndarray]:
            probs_dict: Dict[str, np.ndarray] = {}
            for asp in aspect_cols:
                lg = logits_dict[asp].copy()
                if eval_taus and eval_taus.get(asp, 0.0) > 0.0:
                    priors = np.asarray(aic_per_aspect[asp]["priors"], dtype=np.float64)
                    lg = lg + eval_taus[asp] * np.log(np.clip(priors, 1e-8, 1.0))[None, :]
                lg -= lg.max(axis=1, keepdims=True)
                exp_l = np.exp(lg)
                probs_dict[asp] = exp_l / exp_l.sum(axis=1, keepdims=True)
            return probs_dict

        @staticmethod
        def _tune_eval_taus(
            logits_val: Dict[str, np.ndarray],
            y_val: Dict[str, np.ndarray],
            aic_per_aspect: Dict[str, Dict[str, Any]],
            aspect_cols: List[str],
        ) -> Dict[str, float]:
            best_taus: Dict[str, float] = {}
            for asp in aspect_cols:
                tau_a = float(aic_per_aspect[asp]["logit_adj_tau"])
                priors = np.asarray(aic_per_aspect[asp]["priors"], dtype=np.float64)
                log_p = np.log(np.clip(priors, 1e-8, 1.0))[None, :]
                yt = y_val[asp]
                present = sorted(list(set(yt.tolist())))
                best_f1, best_tau = -1.0, 0.0
                for kappa in [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]:
                    t = kappa * tau_a
                    yp = (logits_val[asp] + t * log_p).argmax(axis=1)
                    f1, _, _ = _macro_f1_single(yt, yp, valid_classes=present)
                    if f1 > best_f1 + 1e-9:
                        best_f1, best_tau = f1, float(t)
                best_taus[asp] = best_tau
            return best_taus

        @torch.no_grad()
        def _predict_logits(
            self,
            model: MultiTaskHoASAIndoBERT,
            loader: DataLoader,
            aspect_cols: List[str],
            valid_masks: torch.Tensor,
        ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
            model.eval()
            all_logits = {a: [] for a in aspect_cols}
            all_trues = {a: [] for a in aspect_cols}
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                logits_list = model(input_ids, attention_mask)
                labels = batch["labels"].numpy()
                for idx, asp in enumerate(aspect_cols):
                    masked = logits_list[idx].masked_fill(~valid_masks[idx].unsqueeze(0), -1e9)
                    all_logits[asp].append(masked.cpu().numpy())
                    all_trues[asp].append(labels[:, idx])
            return (
                {a: np.concatenate(all_trues[a], axis=0) for a in aspect_cols},
                {a: np.concatenate(all_logits[a], axis=0) for a in aspect_cols},
            )

        def _fit_single_run(
            self,
            train_loader: DataLoader,
            val_loader: DataLoader,
            aic_per_aspect: Dict[str, Dict[str, Any]],
            aspect_cols: List[str],
            use_aic: bool,
        ) -> Tuple[MultiTaskHoASAIndoBERT, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
            torch.manual_seed(self.seed)
            base_model = MultiTaskHoASAIndoBERT(
                model_name=self.model_name,
                num_aspects=len(aspect_cols),
                num_classes=len(ASPECT_LABELS),
            ).to(self.device)
            if self.device_ids and len(self.device_ids) > 1:
                print(f"  [MULTI-GPU] Wrapping MultiTaskHoASAIndoBERT across {len(self.device_ids)} GPUs: {self.device_ids}")
                model: nn.Module = nn.DataParallel(base_model, device_ids=self.device_ids)
            else:
                model = base_model
            criterion = MultiTaskHoASALoss(aic_per_aspect, aspect_cols, use_aic=use_aic).to(self.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            total_steps = max(1, len(train_loader) * self.epochs)
            scheduler = get_linear_schedule_with_warmup(
                optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
            )

            default_eval_taus = (
                {a: 0.75 * float(aic_per_aspect[a]["logit_adj_tau"]) for a in aspect_cols} if use_aic else None
            )
            best_val_f1 = -1.0
            best_state = None
            for _ in range(self.epochs):
                model.train()
                for batch in train_loader:
                    optimizer.zero_grad()
                    logits_list = model(batch["input_ids"].to(self.device), batch["attention_mask"].to(self.device))
                    loss = criterion(logits_list, batch["labels"].to(self.device))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()

                y_val, lg_val = self._predict_logits(model, val_loader, aspect_cols, criterion.valid_masks)
                p_val = self._logits_to_probs(lg_val, aic_per_aspect, aspect_cols, default_eval_taus)
                val_metrics = compute_multitask_metrics(y_val, p_val, aspect_cols)
                if val_metrics["joint_10aspect_macro_f1"] > best_val_f1:
                    best_val_f1 = val_metrics["joint_10aspect_macro_f1"]
                    raw_mod = model.module if isinstance(model, nn.DataParallel) else model
                    best_state = {k: v.cpu().clone() for k, v in raw_mod.state_dict().items()}

            if best_state is not None:
                raw_mod = model.module if isinstance(model, nn.DataParallel) else model
                raw_mod.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
            y_val, lg_val = self._predict_logits(model, val_loader, aspect_cols, criterion.valid_masks)
            return model, y_val, lg_val

        def run(self, dataset, aic_per_aspect: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
            aspect_cols = dataset.aspect_cols
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)

            train_df = dataset.train
            effective_aic = aic_per_aspect
            if self.tail_target_count > 0:
                train_df = oversample_multitask_tails(
                    dataset.train,
                    aspect_cols,
                    target_count=self.tail_target_count,
                    max_repeat=self.max_tail_repeat,
                    seed=self.seed,
                )
                effective_aic = AutoImbalanceCalibrator.calibrate_multitask(
                    train_df,
                    aspect_cols,
                    dataset.label_list,
                    val_df=dataset.val,
                    test_df=dataset.test,
                )

            tr_ds = _HoASAMultiTaskDataset(
                train_df["text"].tolist(), self._extract_labels(train_df, aspect_cols), tokenizer, self.max_len
            )
            va_ds = _HoASAMultiTaskDataset(
                dataset.val["text"].tolist(), self._extract_labels(dataset.val, aspect_cols), tokenizer, self.max_len
            )
            te_ds = _HoASAMultiTaskDataset(
                dataset.test["text"].tolist(), self._extract_labels(dataset.test, aspect_cols), tokenizer, self.max_len
            )
            tr_loader = DataLoader(tr_ds, batch_size=self.batch_size, shuffle=True)
            va_loader = DataLoader(va_ds, batch_size=self.batch_size, shuffle=False)
            te_loader = DataLoader(te_ds, batch_size=self.batch_size, shuffle=False)

            aic_model, y_val, lg_aic_val = self._fit_single_run(tr_loader, va_loader, effective_aic, aspect_cols, use_aic=True)
            erm_model, _, lg_erm_val = self._fit_single_run(tr_loader, va_loader, effective_aic, aspect_cols, use_aic=False)

            eval_taus = self._tune_eval_taus(lg_aic_val, y_val, effective_aic, aspect_cols)
            p_aic_val = self._logits_to_probs(lg_aic_val, effective_aic, aspect_cols, eval_taus)
            p_erm_val = self._logits_to_probs(lg_erm_val, effective_aic, aspect_cols, None)

            valid_masks = MultiTaskHoASALoss(effective_aic, aspect_cols, use_aic=True).valid_masks.to(self.device)
            y_test, lg_aic_test = self._predict_logits(aic_model, te_loader, aspect_cols, valid_masks)
            _, lg_erm_test = self._predict_logits(erm_model, te_loader, aspect_cols, valid_masks)

            p_aic_test = self._logits_to_probs(lg_aic_test, effective_aic, aspect_cols, eval_taus)
            p_erm_test = self._logits_to_probs(lg_erm_test, effective_aic, aspect_cols, None)

            weights = AnchorPreservingCalibrator.tune_weights_on_val(p_aic_val, p_erm_val, y_val, aspect_cols)
            p_fused_test = AnchorPreservingCalibrator.blend(p_aic_test, p_erm_test, weights)

            return {
                "erm_anchor": compute_multitask_metrics(y_test, p_erm_test, aspect_cols),
                "aic_multitask": compute_multitask_metrics(y_test, p_aic_test, aspect_cols),
                "aic_anchor_fused": compute_multitask_metrics(y_test, p_fused_test, aspect_cols),
                "eval_taus": eval_taus,
                "anchor_weights": weights,
                "tail_oversample": {
                    "target_count": self.tail_target_count,
                    "max_repeat": self.max_tail_repeat,
                    "orig_train_rows": len(dataset.train),
                    "oversampled_train_rows": len(train_df),
                },
            }
