"""TODO2 - Per-client quality for federated QuAIL.

Quality (percentage of clean cells) is computed separately on every client's
training mask. True in the mask indicates a corrupted cell. 
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _check_and_select_mask(
    frame: pd.DataFrame,
    mask: pd.DataFrame,
    feature_cols: list[str],
    target_column: str,
    split: str,
) -> pd.DataFrame:
    """Check alignment and return the boolean mask restricted to input features."""
    if not isinstance(frame, pd.DataFrame) or not isinstance(mask, pd.DataFrame):
        raise TypeError(f"{split}: data e mask devono essere pandas DataFrame")
    if len(frame) == 0:
        raise ValueError(f"{split}: split vuoto")
    if frame.shape != mask.shape or list(frame.columns) != list(mask.columns):
        raise ValueError(f"{split}: mask e dati devono avere le stesse righe e colonne")
    if mask.isna().to_numpy().any():
        raise ValueError(f"{split}: la mask non può contenere NaN")
    values = mask.to_numpy()
    if not (np.issubdtype(values.dtype, np.bool_) or np.isin(values, [0, 1, False, True]).all()):
        raise ValueError(f"{split}: la mask deve contenere solo True/False o 0/1")
    if mask[target_column].astype(bool).any():
        raise ValueError(f"{split}: la label non deve risultare corrotta")
    return mask.loc[:, feature_cols].astype(bool)


def compute_client_quality(client: dict, target_column: str) -> dict:
    
    train = client["train"]
    val = client["val"]
    if target_column not in train.columns or target_column not in val.columns:
        raise ValueError("La colonna target manca nel train o nella validation")
    feature_cols = [c for c in train.columns if c != target_column]
    if not feature_cols:
        raise ValueError("Nessuna feature disponibile")
    if [c for c in val.columns if c != target_column] != feature_cols:
        raise ValueError("Le feature di train e validation non corrispondono")

    train_mask = _check_and_select_mask(
        train, client["train_mask"], feature_cols, target_column, "train"
    )
    val_mask = _check_and_select_mask(
        val, client["val_mask"], feature_cols, target_column, "val"
    )

    # Mean of True = dirty fraction; 1 - that = quality.
    feature_quality_pct = (1.0 - train_mask.mean(axis=0)) * 100.0
    #sample_quality_train = (1.0 - train_mask.mean(axis=1)).to_numpy() * 100.0
    #sample_quality_val = (1.0 - val_mask.mean(axis=1)).to_numpy() * 100.0

    return {
        "feature_names_raw": feature_cols,
        "feature_quality": feature_quality_pct.to_dict(),  # 0..100, raw columns
        "q_raw": feature_quality_pct.to_numpy(dtype=float) / 100.0,
        #"sample_quality_train": sample_quality_train,  # 0..100 per row
        #"sample_quality_val": sample_quality_val,      # 0..100 per row
        #"overall_quality": 100.0 * (1.0 - train_mask.to_numpy().mean()),
        #"overall_quality_val": 100.0 * (1.0 - val_mask.to_numpy().mean()),
        "mask_train": train_mask.to_numpy(dtype=bool),
        "mask_val": val_mask.to_numpy(dtype=bool),
        "n_samples": {"train": len(train), "val": len(val)},
        "n_features_raw": len(feature_cols),
    }


def add_client_quality(partition_result: dict, target_column: str) -> dict:
    """Return TODO1's output with `quality` metadata added to each client.

    Does not mutate the input dictionary or modify datasets/masks.
    """
    if "clients" not in partition_result:
        raise ValueError("Atteso l'output TODO1: {'clients': ..., 'test': ...}")

    augmented = dict(partition_result)
    augmented["clients"] = {
        client_id: {
            **client,
            "quality": compute_client_quality(client, target_column),
        }
        for client_id, client in partition_result["clients"].items()
    }
    return augmented


def feature_quality_for_preprocessor(quality: dict, preprocessor) -> dict[str, float]:
    """Expand raw quality to transformed column names, as in quail.data.load_data.

    The same raw categorical quality is copied to each one-hot column.
    Unknown transformed columns are explicitly rejected, not silently set to 100%.
    """
    raw_quality = quality["feature_quality"]
    raw_columns = list(raw_quality)
    feature_names_out = list(preprocessor.get_feature_names_out())
    output = {}

    for transformed_name in feature_names_out:
        if transformed_name in raw_quality:
            source = transformed_name  # numeric / unchanged feature
        else:
            candidates = [
                raw_name for raw_name in raw_columns
                if transformed_name.startswith(f"{raw_name}_")
            ]
            if not candidates:
                raise ValueError(
                    f"Feature preprocessata {transformed_name!r} senza corrispondenza: "
                    "controllare il naming del preprocessor"
                )
            source = max(candidates, key=len)
        output[transformed_name] = float(raw_quality[source])
    return output


def q_for_preprocessor(quality: dict, preprocessor) -> np.ndarray:
    """Return q in [0,1], aligned to transformed input columns for QuAIL fit()."""
    mapped = feature_quality_for_preprocessor(quality, preprocessor)
    return np.array(
        [mapped[name] / 100.0 for name in preprocessor.get_feature_names_out()],
        dtype=float,
    )
