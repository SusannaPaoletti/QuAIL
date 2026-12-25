"""TODO3: one federated round of local QuAIL training with Optuna, no aggregation."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import optuna
import torch
import yaml

from quail.nn import build_model
from quail.training import GatedModel, fit
from quail.clientquality import q_for_preprocessor


def new_global_model(n_features: int, n_classes: int, seed: int = 42) -> GatedModel:
    """Common architecture and initial weights for all clients."""
    torch.manual_seed(seed)
    base = build_model(
        input_dim=n_features, output_dim=n_classes,
        task="classification", hidden_neurons=64, num_layers=2,
        dropout=0.0, activation="relu", use_batch_norm="false",
    )
    # Placeholder gate; overwritten with local q in the first round.
    return GatedModel(base_model=base, input_dim=n_features, gate_init="ones")


def _cpu_weights(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def suggest_local_hyperparameters(trial, ranges: dict) -> dict:
    """Original QuAIL search space, restricted to training hyperparameters."""
    hp = {}
    for name in ("epochs", "early_stopping_patience"):
        hp[name] = trial.suggest_int(name, *ranges[name])
    for name in ("batch_size", "optimizer", "lr_scheduler",
                 "gate_quality_weighting", "gate_loss_scheduler"):
        hp[name] = trial.suggest_categorical(name, ranges[f"{name}_choices"])
    for name in ("learning_rate", "weight_decay", "gate_loss_weight"):
        bounds = ranges[name]
        hp[name] = trial.suggest_float(
            name, *bounds[:2], log=len(bounds) > 2 and bounds[2] == "log"
        )
    # Architecture and gate initialization are not optimized locally.
    # gate_anchor_interval is omitted: training.py uses a fixed anchor.
    return hp


def train_one_client(client_id, client, global_weights, preprocessor,
                     class_to_index, n_classes: int, *, hp_ranges: dict,
                     n_trials: int, seed: int = 42, sampler_seed: int = 42,
                     initialize_gate: bool = True, device: str = "cpu") -> dict:
    """Independent local study; returns the best trial's restored weights."""
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")

    train, val = client["train"], client["val"]
    target = client.get("target_column", "cls_class")

    X_train = np.asarray(preprocessor.transform(train.drop(columns=[target])), dtype=np.float32)
    X_val = np.asarray(preprocessor.transform(val.drop(columns=[target])), dtype=np.float32)
    y_train = np.array([class_to_index[v] for v in train[target]], dtype=np.int64)
    y_val = np.array([class_to_index[v] for v in val[target]], dtype=np.int64)
    if not len(y_train) or not len(y_val):
        raise ValueError(f"Client {client_id}: empty train/validation")
    if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
        raise ValueError(f"Client {client_id}: NaN/inf after preprocessing")

    q = np.asarray(q_for_preprocessor(client["quality"], preprocessor), dtype=np.float32)
    if q.shape != (X_train.shape[1],) or X_val.shape[1] != len(q):
        raise ValueError(f"Client {client_id}: incompatible q/X dimensions")
    if not np.isfinite(q).all() or ((q < 0) | (q > 1)).any():
        raise ValueError(f"Client {client_id}: q outside [0,1]")

    # Build a single immutable local starting state for all trials.
    initial_model = new_global_model(len(q), n_classes, seed=seed)
    initial_model.load_state_dict(global_weights, strict=True)
    if initialize_gate:
        with torch.no_grad():
            initial_model.gate.copy_(torch.as_tensor(q, dtype=initial_model.gate.dtype))
    initial_gate = initial_model.gate.detach().cpu().numpy().copy()

    best = None

    def objective(trial):
        nonlocal best
        hp = suggest_local_hyperparameters(trial, hp_ranges)
        # Each trial starts with exactly the same local state (including g).
        model = copy.deepcopy(initial_model)
        model, history = fit(
            model, X_train, y_train, X_val, y_val,
            task="classification",
            **hp,
            use_gate="true", feature_quality=q,
            use_class_weights="false",
            federated_local=False, num_classes_override=n_classes,
            random_seed=seed, verbose=0, device=device,
        )

        # fit restores the model with the highest validation F1.
        scores = np.asarray(history["val_f1"], dtype=float)
        if not len(scores) or not np.isfinite(scores).all():
            raise ValueError(f"Client {client_id}: invalid validation F1")
        idx = int(np.argmax(scores))
        score = float(scores[idx])
        weights = _cpu_weights(model)
        if not all(torch.isfinite(v).all().item() for v in weights.values()):
            raise ValueError(f"Client {client_id}: non-finite model weights")

        trial.set_user_attr("best_epoch", idx + 1)
        trial.set_user_attr("n_epochs_trained", len(scores))

        # Sequential trials: retain only the best state, not all models.
        # Strict comparison keeps the first trial in case of equal scores.
        if best is None or score > best["val_f1"]:
            best = {
                "weights": weights,
                "num_samples": len(y_train),
                "q": q.copy(),
                "initial_gate": initial_gate.copy(),
                "train_loss": float(history["train_loss"][idx]),
                "val_loss": float(history["val_loss"][idx]),
                "val_accuracy": float(history["val_accuracy"][idx]),
                "val_f1": score,
                "best_epoch": idx + 1,
                "n_epochs_trained": len(scores),
                "best_trial": trial.number,
                "best_hyperparameters": dict(hp),
                "history": history,
            }
        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=sampler_seed),
    )
    # fit resets global RNGs; sequential trials avoid seed interference.
    study.optimize(objective, n_trials=n_trials, n_jobs=1)

    if best is None or best["best_trial"] != study.best_trial.number:
        raise RuntimeError(f"Client {client_id}: best model not found")
    best["n_trials"] = len(study.trials)
    best["trial_scores"] = {t.number: t.value for t in study.trials}
    return best


def train_all_clients(results: dict, preprocessor, class_to_index: dict,
                      target_column: str = "cls_class",
                      global_weights: dict | None = None, seed: int = 42,
                      *, config: dict | None = None, n_trials: int | None = None,
                      initialize_gate: bool | None = None,
                      device: str = "cpu") -> tuple[dict, dict]:
    """One round; returns local best updates and unchanged incoming weights."""
    clients = results["clients"]
    if not clients:
        raise ValueError("No clients in results['clients']")
    n_features = len(preprocessor.get_feature_names_out())
    n_classes = len(class_to_index)
    if n_classes < 2 or set(class_to_index.values()) != set(range(n_classes)):
        raise ValueError("class_to_index must contain consecutive indices from 0")

    if config is None:
        with Path("config.yaml").open(encoding="utf-8") as f:
            config = yaml.safe_load(f)
    hp_ranges = config["hyperparameter_ranges"]
    if n_trials is None:
        n_trials = config.get("federated", {}).get("local_training", {}).get(
            "n_trials", config["n_trials"]
        )
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    sampler_seed = int(config.get("optuna_sampler_seed", seed))

    # By default only initialize local gates in the first round.
    # Explicit True also permits supplied first-round global weights.
    if initialize_gate is None:
        initialize_gate = global_weights is None

    model = new_global_model(n_features, n_classes, seed=seed)
    if global_weights is not None:
        model.load_state_dict(global_weights, strict=True)
    incoming_weights = _cpu_weights(model)

    updates = {}
    for i, (cid, client) in enumerate(clients.items()):
        local_client = {**client, "target_column": target_column}
        updates[cid] = train_one_client(
            cid, local_client, incoming_weights, preprocessor,
            class_to_index, n_classes=n_classes,
            hp_ranges=hp_ranges, n_trials=n_trials,
            seed=seed + i, sampler_seed=sampler_seed + i,
            initialize_gate=initialize_gate, device=device,
        )
    return updates, incoming_weights
