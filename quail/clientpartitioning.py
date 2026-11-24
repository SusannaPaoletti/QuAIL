"""Client partitioning for QuAIL: stratified IID and Dirichlet label non-IID.

"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml


CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"

# Distinguishes an omitted parameter from an explicit None.
_UNSET = object()


def _load_partitioning_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config["federated"]["partitioning"]


def _slice_rows(data, indices):
    if data is None:
        return None
    if hasattr(data, "iloc"):
        return data.iloc[indices].copy()
    return data[indices].copy()


def _balanced_class_allocation(class_indices, buckets, rng, start):
    shuffled = rng.permutation(class_indices)
    n = len(buckets)
    for j, idx in enumerate(shuffled):
        buckets[(start + j) % n].append(int(idx))
    return (start + len(shuffled)) % n


def _non_iid_buckets(
    class_ids,
    num_clients,
    level,
    rng,
    alpha,
    max_size_ratio,
    max_attempts,
    min_samples_per_client,
):
    """Allocate each class with Dirichlet proportions; retry if sizes are too unequal."""
    
    n_classes = int(class_ids.max()) + 1

    for _ in range(max_attempts):
        buckets = [[] for _ in range(num_clients)]

        for class_id in range(n_classes): #dirichlet viene applicato per ogni classe
            # mescolo le righe della classe, per non assegnare i campioni seguendo l'ordine originale del dataset
            indices = rng.permutation(np.flatnonzero(class_ids == class_id))

            # genero casualmente una proporzione per ciascun client.
            proportions = rng.dirichlet(np.full(num_clients, alpha)) #con np.full creo un array contentente alpha ripetuto una volta per ogni client

            # trasformo le proporzioni in numeri di righe, es se ho 300  campioni malati e proportions= [0.60 0.10 0.05 0.25]
            # => counts=[180 30 15 75] 
            counts = rng.multinomial(len(indices), proportions)

            # assegno gli indici ai client
            start = 0
            for client_id, count in enumerate(counts):
                buckets[client_id].extend(indices[start:start + count].tolist())
                start += count

        #controllo sui numeri di righe dei client per avere un numero di righe non sbilanciato tra i client
        sizes = [len(bucket) for bucket in buckets]
        if (min(sizes) >= min_samples_per_client
                and (max_size_ratio is None 
                     or max(sizes) <= max_size_ratio * min(sizes))):
            return buckets

    raise RuntimeError(
        "Nessuna partizione Dirichlet ha rispettato i vincoli dopo "
        f"{max_attempts} tentativi (livello={level}, alpha={alpha}). "
        # prova ad aumentare max_size_ratio, ridurre num_clients o scegliere valori alpha meno estremi
    )


def partition_clients(
    X,
    y,
    mask=None,
    num_clients=_UNSET,
    distribution=_UNSET,
    heterogeneity_level=_UNSET,
    min_samples_per_client=_UNSET,
    seed=_UNSET,
    max_size_ratio=_UNSET,
    max_attempts=_UNSET,
):
    # prendo i valori da config.yaml
    config = _load_partitioning_config()

    if num_clients is _UNSET:
        num_clients = config["num_clients"]

    if distribution is _UNSET:
        distribution = config["distribution"]

    if heterogeneity_level is _UNSET:
        heterogeneity_level = config["heterogeneity_level"]

    if min_samples_per_client is _UNSET:
        min_samples_per_client = config["min_samples_per_client"]

    if seed is _UNSET:
        seed = config["seed"]

    if max_size_ratio is _UNSET:
        max_size_ratio = config["max_size_ratio"]

    if max_attempts is _UNSET:
        max_attempts = config["max_attempts"]

    
    dirichlet_alpha = config["dirichlet_alpha"]
    """Controlli vari"""
    if distribution not in {"iid", "non_iid"}:
        raise ValueError("distribution deve essere 'iid' o 'non_iid'")
    if isinstance(num_clients, (bool, np.bool_)) or not isinstance(num_clients, (int, np.integer)) or num_clients < 2:
        raise ValueError("num_clients deve essere un intero >= 2")
    if isinstance(min_samples_per_client, (bool, np.bool_)) or not isinstance(min_samples_per_client, (int, np.integer)) or min_samples_per_client < 1:
        raise ValueError("min_samples_per_client deve essere un intero >= 1")
    if distribution == "non_iid" and (isinstance(heterogeneity_level, (bool, np.bool_)) or heterogeneity_level not in dirichlet_alpha):
        raise ValueError("heterogeneity_level deve essere un intero da 1 a 5")
    if distribution == "non_iid":
        alpha = dirichlet_alpha[heterogeneity_level]

        if (
            isinstance(alpha, (bool, np.bool_))
            or not isinstance(alpha, (int, float, np.integer, np.floating))
            or not np.isfinite(alpha)
            or alpha <= 0
        ):
            raise ValueError("Dirichlet alpha deve essere un numero positivo e finito")
    if max_size_ratio is not None and (not isinstance(max_size_ratio, (int, float, np.integer, np.floating)) or isinstance(max_size_ratio, (bool, np.bool_)) or not np.isfinite(max_size_ratio) or max_size_ratio < 1):
        raise ValueError("max_size_ratio deve essere >= 1 o None")
    if isinstance(max_attempts, (bool, np.bool_)) or not isinstance(max_attempts, (int, np.integer)) or max_attempts < 1:
        raise ValueError("max_attempts deve essere un intero >= 1")

    labels = np.asarray(y)
    if labels.ndim != 1:
        raise ValueError("y deve essere monodimensionale")
    n_rows = len(labels)
    if not hasattr(X, "shape") or len(X.shape) != 2:
        raise ValueError("X deve essere bidimensionale")
    if mask is not None and (not hasattr(mask, "shape") or len(mask.shape) != 2):
        raise ValueError("mask deve essere bidimensionale")
    if X.shape[0] != n_rows or (mask is not None and mask.shape[0] != n_rows):
        raise ValueError("X, y e mask devono avere lo stesso numero di righe")
    if n_rows < num_clients * min_samples_per_client:
        raise ValueError("Troppi client o minimo di righe troppo alto per il dataset")

    # controllo label mancanti
    try:
        import pandas as pd
        if pd.isna(labels).any():
            raise ValueError("y contiene label mancanti")
    except ImportError:
        pass

    rng = np.random.default_rng(seed)
    classes, class_ids = np.unique(labels, return_inverse=True)
    buckets = [[] for _ in range(num_clients)]

    if distribution == "iid":
        offset = 0
        for class_id in range(len(classes)):
            indices = np.flatnonzero(class_ids == class_id)
            offset = _balanced_class_allocation(indices, buckets, rng, offset)
    else:
        buckets = _non_iid_buckets(
            class_ids,
            num_clients,
            heterogeneity_level,
            rng,
            alpha,
            max_size_ratio,
            max_attempts,
            min_samples_per_client,
        )

    result = {}
    all_indices = []
    for client_id, bucket in enumerate(buckets):
        indices = rng.permutation(np.asarray(bucket, dtype=int))
        all_indices.extend(indices.tolist())
        result[client_id] = {
            "X": _slice_rows(X, indices),
            "y": _slice_rows(y, indices),
            "mask": _slice_rows(mask, indices),
            "indices": indices,
        }

    if len(all_indices) != n_rows or len(set(all_indices)) != n_rows:
        raise RuntimeError("Errore: partizione incompleta o righe duplicate")
    sizes = [len(client["indices"]) for client in result.values()]
    if min(sizes) < min_samples_per_client:
        raise RuntimeError("Errore: client con troppo poche righe")
    if distribution == "iid" and max(sizes) - min(sizes) > 1:
        raise RuntimeError("Errore: dimensioni dei client IID non bilanciate")
    if distribution == "non_iid" and max_size_ratio is not None and max(sizes) > max_size_ratio * min(sizes):
        raise RuntimeError("Errore: rapporto dimensioni non-IID oltre il limite")
    return result
