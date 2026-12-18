"""Optional pseudo-label consistency trainer for Cora text-rich experiments."""

from __future__ import annotations

import torch


def calibrate_pseudo_targets(
    targets: torch.Tensor,
    gold_labels: torch.Tensor,
    train_mask: torch.Tensor,
    *,
    smoothing: float = 1.0,
) -> torch.Tensor:
    """Estimate P(gold | pseudo class) using training nodes only."""
    if targets.ndim != 2 or gold_labels.shape != train_mask.shape or targets.shape[0] != gold_labels.shape[0]:
        raise ValueError("Pseudo targets, labels, and train mask are not aligned")
    if smoothing < 0:
        raise ValueError("smoothing must be non-negative")
    num_classes = targets.shape[1]
    pseudo_class = targets.argmax(dim=1)
    confidence = targets.max(dim=1).values
    matrix = torch.full(
        (num_classes, num_classes), smoothing, dtype=targets.dtype, device=targets.device
    )
    eligible = train_mask & targets.sum(dim=1).gt(0)
    for predicted in range(num_classes):
        group = eligible & pseudo_class.eq(predicted)
        if bool(group.any()):
            counts = torch.bincount(gold_labels[group], minlength=num_classes).to(targets.dtype)
            matrix[predicted] += counts
    matrix /= matrix.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return matrix[pseudo_class] * confidence.unsqueeze(1)


def fuse_model_and_pseudo_log_probs(
    logits: torch.Tensor,
    pseudo_targets: torch.Tensor,
    *,
    beta: float,
) -> torch.Tensor:
    if logits.shape != pseudo_targets.shape:
        raise ValueError("Model logits and pseudo targets must have equal shape")
    if beta < 0:
        raise ValueError("beta must be non-negative")
    model_log_probs = torch.log_softmax(logits, dim=1)
    if beta == 0:
        return model_log_probs
    row_sums = pseudo_targets.sum(dim=1, keepdim=True)
    normalized = pseudo_targets / row_sums.clamp_min(1e-12)
    uniform = torch.full_like(normalized, 1.0 / normalized.shape[1])
    normalized = torch.where(row_sums.gt(0), normalized, uniform)
    return model_log_probs + beta * normalized.clamp_min(1e-8).log()


def pseudo_label_consistency_loss(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    *,
    confidence_min: float,
    eligible: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if log_probs.shape != targets.shape:
        raise ValueError(f"Shape mismatch: logits={log_probs.shape}, targets={targets.shape}")
    confidence = targets.max(dim=1).values
    selected = confidence.ge(confidence_min) & targets.sum(dim=1).gt(0)
    if eligible is not None:
        if eligible.shape != selected.shape:
            raise ValueError("eligible mask must match the node dimension")
        selected &= eligible
    if not bool(selected.any()):
        return log_probs.sum() * 0.0, selected
    normalized_targets = targets[selected] / targets[selected].sum(dim=1, keepdim=True)
    per_node = -(normalized_targets * log_probs[selected]).sum(dim=1)
    return (per_node * confidence[selected]).mean(), selected


def build_pseudo_label_trainer():
    """Import DHG-Bench lazily so pure loss tests do not need path mutation."""
    import time

    import torch.nn as nn
    import torch.nn.functional as F
    from tqdm import trange

    from lib_utils.metrics import evaluate
    from lib_utils.train_agent import Trainer

    class PseudoLabelTrainer(Trainer):
        """Preserve HGNN supervision while adding cached LLM consistency."""

        def semi_node_cls_training(self, model, data, masks, args):
            if args.method != "HGNN":
                raise ValueError("PseudoLabelTrainer is currently restricted to HGNN")
            targets = torch.load(
                args.pseudo_label_file, map_location=args.device, weights_only=True
            ).float()
            if targets.shape != (data.x.shape[0], data.num_classes):
                raise ValueError(
                    f"Pseudo labels must have shape {(data.x.shape[0], data.num_classes)}, "
                    f"got {tuple(targets.shape)}"
                )
            row_sums = targets.sum(dim=1)
            valid_sums = row_sums.eq(0) | ((row_sums > 0) & (row_sums <= 1.0 + 1e-5))
            if not bool(valid_sums.all()):
                raise ValueError("Pseudo-label row mass must be in [0, 1]")
            if args.pseudo_label_calibration == "train_confusion":
                targets = calibrate_pseudo_targets(
                    targets,
                    data.y,
                    masks["train"],
                    smoothing=args.pseudo_label_calibration_smoothing,
                )

            criterion = nn.NLLLoss()
            start_time = time.time()
            model.reset_parameters()
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
            selected_count = 0
            for epoch in trange(args.epochs):
                model.train()
                optimizer.zero_grad()
                logits, _ = model(data)
                log_probs = F.log_softmax(logits, dim=1)
                supervised = criterion(log_probs[masks["train"]], data.y[masks["train"]])
                eligible = None
                if args.pseudo_label_scope == "unlabeled":
                    eligible = ~masks["train"]
                consistency, selected = pseudo_label_consistency_loss(
                    log_probs,
                    targets,
                    confidence_min=args.pseudo_label_confidence_min,
                    eligible=eligible,
                )
                selected_count = int(selected.sum().item())
                loss = supervised + args.pseudo_label_alpha * consistency
                loss.backward()
                if args.clip_grad:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_thresh)
                optimizer.step()
                if (epoch + 1) % args.display_step == 0:
                    result = evaluate(model, data, masks)
                    print(
                        f"Epoch: {epoch+1:02d}, Train Acc: {100*result[0]:.2f}%, "
                        f"Valid Acc: {100*result[1]:.2f}%, Test  Acc: {100*result[2]:.2f}%"
                    )
            self.train_time = time.time() - start_time
            args.pseudo_label_selected_nodes = selected_count
            print(f"Training Time: {self.train_time:.2f}")

    return PseudoLabelTrainer


def build_pseudo_label_evaluator():
    """Construct a default-compatible evaluator with optional output fusion."""
    from collections import defaultdict

    from lib_utils.eval_agent import Evaluator
    from lib_utils.metrics import accuracy

    class PseudoLabelEvaluator(Evaluator):
        @torch.no_grad()
        def node_cls_evaluation(self, model, data, masks, result=None):
            if result is None:
                model.eval()
                logits, _ = model(data)
            else:
                logits = result
            targets = torch.load(
                self.args.pseudo_eval_file,
                map_location=logits.device,
                weights_only=True,
            ).float()
            fused = fuse_model_and_pseudo_log_probs(
                logits, targets, beta=self.args.pseudo_eval_beta
            )
            return {"acc": accuracy(fused, data.y, masks)}

    return PseudoLabelEvaluator
