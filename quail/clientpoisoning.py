"""Federated QuAIL data corruption.

1. Reserve one clean global test set.
2. Partition the remaining rows among clients (IID / Dirichlet non-IID).
3. Split each client into local train and validation sets.
4. Poison both local splits using the same client feature-tier assignment.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from scripts.poison_data import DataPoisoner
from quail.clientpartitioning import partition_clients

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"
_UNSET = object()


def _load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _preset_noise_percentages(config, preset):
    noise = config["noise"]
    rates_by_preset = config["presets"]["rates"]
    rates = rates_by_preset.get(preset, rates_by_preset.get(str(preset)))
    if rates is None:
        raise ValueError(f"Preset {preset} non trovato in config.yaml")
    mild_frac = 1.0 - noise["moderate_frac"] - noise["heavy_frac"] - noise["severe_frac"]
    return {
        "mild": (mild_frac, rates["mild"]),
        "moderate": (noise["moderate_frac"], rates["moderate"]),
        "heavy": (noise["heavy_frac"], rates["heavy"]),
        "severe": (noise["severe_frac"], rates["severe"]),
    }, rates


def _feature_tiers(config, preset, feature_cols, reference_df, seed, clean_feature_frac):
    noise_percentages, rates = _preset_noise_percentages(config, preset)
    poisoner = DataPoisoner(
        seed=seed,
        noise_percentages=noise_percentages,
        clean_feature_frac=clean_feature_frac,
    )
    mapping = poisoner._create_stratified_noise_distribution(feature_cols, reference_df)
    tiers = {}
    for col in feature_cols:
        rate = mapping.get(col, 0.0)
        tiers[col] = "clean" if rate == 0 else min(
            rates, key=lambda tier: abs(rates[tier] - rate)
        )
    return tiers


def _rates_from_tiers(config, preset, tiers):
    _, rates = _preset_noise_percentages(config, preset)
    return {col: (0.0 if tier == "clean" else rates[tier]) for col, tier in tiers.items()}


def poison_client(df, preset, seed=42, mode="ar", column_noise_dist=None,
                  clean_feature_frac=None):
    config = _load_config()["poisoning"]
    noise_percentages, _ = _preset_noise_percentages(config, preset)
    if mode not in {"ar", "nar"}:
        raise ValueError("mode deve essere 'ar' o 'nar'")
    if clean_feature_frac is None:
        clean_feature_frac = config["noise"]["clean_feature_frac"]
    if not 0 <= clean_feature_frac <= 1:
        raise ValueError("clean_feature_frac deve essere tra 0 e 1")
    feature_cols = [c for c in df.columns if c.startswith(("num_", "cat_"))]
    if column_noise_dist is not None:
        invalid = set(column_noise_dist) - set(feature_cols)
        if invalid:
            raise ValueError(f"Colonne non valide: {sorted(invalid)}")
        if any(not 0 <= rate <= 1 for rate in column_noise_dist.values()):
            raise ValueError("I tassi di corruzione devono essere tra 0 e 1")

    poisoner = DataPoisoner(
        seed=seed,
        noise_percentages=noise_percentages,
        clean_feature_frac=clean_feature_frac,
    )
    
    if mode == "ar":
        return poisoner.poison_ar(
            df.copy(), column_noise_dist=column_noise_dist,
            **{k: v for k, v in config.get("ar", {}).items() if k.startswith("enable_")},
        )
    return poisoner.poison_nar(
        df.copy(), column_noise_dist=column_noise_dist,
        **{k: v for k, v in config.get("nar", {}).items() if k.startswith("enable_")},
    )


def _normalize_client_values(values, num_clients, name):
    if isinstance(values, dict):
        if set(values) != set(range(num_clients)):
            raise ValueError(f"{name}: attesi gli ID client 0..{num_clients - 1}")
        return [values[i] for i in range(num_clients)]
    if not isinstance(values, (list, tuple)) or len(values) != num_clients:
        raise ValueError(f"{name} deve contenere {num_clients} valori")
    return list(values)


def _split_indices(indices, labels, test_size, seed, split_name):
    
    labels = np.asarray(labels)
    counts = pd.Series(labels).value_counts()
    n_test = int(np.ceil(len(indices) * test_size))
    n_train = len(indices) - n_test
    can_stratify = (
        len(counts) > 1 and counts.min() >= 2
        and n_test >= len(counts) and n_train >= len(counts)
    )
    if split_name == "global" and not can_stratify:
        raise ValueError("Impossibile creare un test globale stratificato: classi troppo rare")
    return train_test_split(
        indices, test_size=test_size, random_state=seed,
        shuffle=True, stratify=labels if can_stratify else None,
    )


def partition_and_poison(
    df, target_column,
    client_presets=_UNSET,
    distribution=_UNSET,
    heterogeneity_level=_UNSET,
    seed=_UNSET,
    mode=_UNSET,
    corruption_distribution=_UNSET,
    client_clean_feature_fracs=_UNSET,
    val_size=_UNSET,
    shuffle_client_profiles=False,
    profile_seed=None,
):
    
    config = _load_config()
    corr_cfg = config["federated"]["corruption"]
    part_cfg = config["federated"]["partitioning"]

    num_clients = part_cfg["num_clients"]
    if client_presets is _UNSET:
        client_presets = corr_cfg["client_presets"]
    if client_clean_feature_fracs is _UNSET:
        client_clean_feature_fracs = corr_cfg["client_clean_feature_fracs"]
    if distribution is _UNSET:
        distribution = part_cfg["distribution"]
    if heterogeneity_level is _UNSET:
        heterogeneity_level = part_cfg["heterogeneity_level"]
    if seed is _UNSET:
        seed = part_cfg["seed"]
    if mode is _UNSET:
        mode = corr_cfg["mode"]
    if corruption_distribution is _UNSET:
        corruption_distribution = corr_cfg["scenario"]
    if val_size is _UNSET:
        val_size = corr_cfg["val_size"]

    if target_column not in df.columns:
        raise ValueError(f"Target column {target_column!r} non trovata")
    if df[target_column].isna().any():
        raise ValueError("La colonna target contiene label mancanti")
    if not 0 < config["test_size"] < 1 or not 0 < val_size < 1:
        raise ValueError("test_size e val_size devono essere compresi tra 0 e 1")
    if mode not in {"ar", "nar"}:
        raise ValueError("mode deve essere 'ar' o 'nar'")
    scenario = {"non_uniform": "non_uniform_c"}.get(corruption_distribution, corruption_distribution)
    if scenario not in {"uniform", "non_uniform_a", "non_uniform_b", "non_uniform_c"}:
        raise ValueError("Scenario di corruzione non valido")

    presets = _normalize_client_values(client_presets, num_clients, "client_presets")
    clean_fracs = _normalize_client_values(client_clean_feature_fracs, num_clients,
                                            "client_clean_feature_fracs")
    for value in clean_fracs:
        if not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Le quote di colonne pulite devono essere tra 0 e 1")
    if scenario in {"uniform", "non_uniform_b"} and len(set(presets)) != 1:
        raise ValueError("Lo scenario selezionato richiede lo stesso preset per tutti")
    if scenario != "non_uniform_c" and len(set(clean_fracs)) != 1:
        raise ValueError("Solo non_uniform_c permette quote di colonne pulite diverse")

    poison_cfg = config["poisoning"]
    for preset in presets:
        _preset_noise_percentages(poison_cfg, preset)

    
    shared_tiers_reference_preset = presets[0]

    # i profili sono assegnati casualmente agli ID dei client, ma in modo riproducibile
    if shuffle_client_profiles and scenario in {"non_uniform_a", "non_uniform_c"}:
        effective_profile_seed = int(seed) + 10000 if profile_seed is None else int(profile_seed)
        rng = np.random.default_rng(effective_profile_seed)
        permutation = rng.permutation(num_clients)
        presets = [presets[i] for i in permutation]
        clean_fracs = [clean_fracs[i] for i in permutation]

    # 1) ONE clean global test set, stratified by label.
    positions = np.arange(len(df))
    pool_indices, test_indices = _split_indices(
        positions, df[target_column].to_numpy(), config["test_size"],
        seed, "global",
    )
    pool_df = df.iloc[pool_indices].copy().reset_index(drop=True)
    test_df = df.iloc[test_indices].copy().reset_index(drop=True)

    # 2) partition ONLY the global training pool.
    X_pool = pool_df.drop(columns=[target_column])
    clients = partition_clients(
        X=X_pool.to_numpy(),
        y=pool_df[target_column].to_numpy(),
        num_clients=num_clients,
        distribution=distribution,
        heterogeneity_level=heterogeneity_level,
        seed=seed,
    )
    feature_cols = [c for c in X_pool.columns if c.startswith(("num_", "cat_"))]

    # shared assignment is created only from the global TRAINING POOL.
    shared_tiers = None
    if scenario in {"uniform", "non_uniform_a"}:
        shared_tiers = _feature_tiers(
            poison_cfg, shared_tiers_reference_preset, feature_cols, X_pool,
            seed + 10000, clean_fracs[0],
        )

    results = {}
    for client_id, client in clients.items():
        # 3) each client has its own training/validation split.
        client_pool_positions = np.asarray(client["indices"])
        client_df = pool_df.iloc[client_pool_positions].copy().reset_index(drop=True)
        local_positions = np.arange(len(client_df))
        tr_pos, val_pos = _split_indices(
            local_positions, client_df[target_column].to_numpy(), val_size,
            seed + 20000 + client_id, "local",
        )
        train_df = client_df.iloc[tr_pos].copy().reset_index(drop=True)
        val_df = client_df.iloc[val_pos].copy().reset_index(drop=True)
        train_indices = pool_indices[client_pool_positions[tr_pos]]
        val_indices = pool_indices[client_pool_positions[val_pos]]

        # one tier assignment per hospital; identical on train and validation
        tiers = shared_tiers
        if tiers is None:
            tiers = _feature_tiers(
                poison_cfg, presets[client_id], feature_cols,
                train_df.drop(columns=[target_column]),
                seed + 30000 + client_id, clean_fracs[client_id],
            )
        column_noise_dist = _rates_from_tiers(poison_cfg, presets[client_id], tiers)

        # 4) BOTH local splits are corrupted; global test is NEVER poisoned
        poisoned_train, train_mask = poison_client(
            train_df, presets[client_id], seed=seed + 40000 + client_id * 2,
            mode=mode, column_noise_dist=column_noise_dist,
            clean_feature_frac=clean_fracs[client_id],
        )
        poisoned_val, val_mask = poison_client(
            val_df, presets[client_id], seed=seed + 40001 + client_id * 2,
            mode=mode, column_noise_dist=column_noise_dist,
            clean_feature_frac=clean_fracs[client_id],
        )
        results[client_id] = {
            "train": poisoned_train,
            "train_mask": train_mask,
            "val": poisoned_val,
            "val_mask": val_mask,
            "train_indices": train_indices,
            "val_indices": val_indices,
            "preset": presets[client_id],
            "clean_feature_frac": clean_fracs[client_id],
            "tiers": dict(tiers),
            "column_noise_dist": column_noise_dist,
        }

    return {"clients": results, "test": test_df, "test_indices": test_indices}
