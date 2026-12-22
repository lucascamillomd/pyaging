import gc
import gzip
import json
import os
import re
import warnings
from copy import deepcopy
from functools import lru_cache
from importlib import resources
from numbers import Integral

import anndata
import numpy as np
import torch
from scipy import sparse

try:
    import cupy as cp

    CUPY_AVAILABLE = cp.cuda.is_available()
except Exception:
    CUPY_AVAILABLE = False

from ..models._base_models import pyagingModel
from ..preprocess._preprocess_utils import _REQUIRED_COVARIATES
from ..preprocess._tage import _prepare_tage
from ..utils._feature_ranges import resolve_feature_bounds
from ..utils._hf import PyAgingResourceNotFoundError, download_clock_weights
from ..utils._utils import progress

# Whole-cohort preprocessing a clock can ask ``predict_age`` to run for it, by
# name. A transform takes the raw AnnData and returns a samples x features
# frame; it must not write to ``adata.X``, since the other clocks in the same
# call still read the original matrix.
COHORT_TRANSFORMS = {"tage": _prepare_tage}


@progress("Run the cohort transform")
def apply_cohort_transform(
    adata: anndata.AnnData,
    transform_name: str,
    dir: str,
    logger,
    indent_level: int = 2,
):
    """Run the named cohort transform over the whole input and return its frame."""
    try:
        transform = COHORT_TRANSFORMS[transform_name]
    except KeyError:
        message = (
            f"This clock asks for a cohort transform named {transform_name!r}, which this version of "
            f"pyaging does not provide. Known transforms: {sorted(COHORT_TRANSFORMS)}."
        )
        logger.error(message, indent_level=indent_level + 1)
        raise ValueError(message) from None
    return transform(adata, dir=dir, logger=logger)


def load_clock(
    clock_name: str,
    device: str = "cpu",
    dir: str = "pyaging_data",
    logger=None,
    indent_level: int = 2,
    verbose: bool = True,
) -> "pyagingModel":
    """
    Loads the specified aging clock from Hugging Face and returns its components.

    This function downloads the weights and configuration of a specified aging clock from
    Hugging Face. This allows users to instantiate and use the clock in their analyses.

    Parameters
    ----------
    clock_name : str
        The name of the aging clock to be loaded. This name identifies the clock's weights
        and configuration on Hugging Face. Case-insensitive.

    device : str, optional
        Device to move the clock to, 'cpu' or 'cuda'. Defaults to 'cpu'.

    dir : str, optional
        Retained for backward compatibility. Hugging Face files use its standard cache.

    logger : optional
        Internal pipeline logger. Leave as None when calling directly; the
        progress display handles output.

    indent_level : int, optional
        Indentation level for internal pipeline logging, by default 2.

    verbose : bool, optional
        Whether to show the progress display for direct calls. Defaults to True.

    Returns
    -------
    pyagingModel
        A clock model

    Notes
    -----
    The clock's weights and configuration are stored in a .pt (PyTorch) file on Hugging Face.
    If the requested clock is unavailable, the function raises a ``NameError``.

    The logger is used extensively for progress tracking and information logging, enhancing
    transparency and user experience.

    Examples
    --------
    >>> clock = load_clock("horvath2013")

    """
    clock_name = clock_name.strip().lower()
    if logger is not None:
        return _load_clock_impl(clock_name, device, dir, logger, indent_level)

    # Direct user call: run under the display instead of a plumbed logger.
    # Imported here to avoid a predict <-> logger import cycle.
    from ..logger._live import live_step

    with live_step(f"loading {clock_name}", verbose) as (step, pipeline_logger):
        model = _load_clock_impl(clock_name, device, dir, pipeline_logger, indent_level)
        step.done(f"{clock_name} ready on {device}")
    return model


def _load_clock_impl(clock_name: str, device: str, dir: str, logger, indent_level: int):
    try:
        weights_path = download_clock_weights(clock_name, dir, logger, indent_level=indent_level)
    except PyAgingResourceNotFoundError as exc:
        from pyaging import __version__

        message = (
            f"Clock {clock_name} is not available on pyaging {__version__}. "
            "This clock may require a newer pyaging release; check PyPI and run "
            "`pip install --upgrade pyaging` if a newer version is available. "
            "Please refer to the clock names in the clock glossary table "
            "in the package documentation page: pyaging.readthedocs.io"
        )
        logger.error(message, indent_level=indent_level + 1)
        raise NameError(message) from exc

    # Restore on CPU even when the weights were saved from a CUDA device. The
    # explicit transfer below then respects the caller's selected device.
    # Mapping the file avoids a second copy of the weights in memory.
    try:
        clock = torch.load(weights_path, weights_only=False, map_location="cpu", mmap=True)
    except RuntimeError:
        # Files in PyTorch's older, non-zip format cannot be mapped.
        clock = torch.load(weights_path, weights_only=False, map_location="cpu")

    clock.to(torch.float64)
    clock.to(device)
    clock.eval()

    return clock


def _check_masked_view(adata):
    # AnnData exposes the underlying numbers of a masked array as an
    # unmasked ArrayView and discards its mask on the first write to obsm.
    if adata.is_view and not adata.isbacked and np.ma.is_masked(getattr(adata.X, "base", None)):
        raise ValueError(
            "A masked AnnData view loses its mask on write. Replace masked entries with NaN before slicing."
        )


@progress("Check features in adata")
def check_features_in_adata(
    adata: anndata.AnnData,
    model: pyagingModel,
    logger,
    indent_level: int = 2,
) -> None:
    """
    Align input features in model order under ``adata.obsm["X_{clock_name}"]``.

    Absent columns use the clock's reference vector when available. Otherwise
    eligible human DNA methylation clocks use packaged CpG medians where
    available, and all remaining absent features use zero. The input matrix
    and feature names are unchanged.

    Parameters
    ----------
    adata : anndata.AnnData
        The AnnData object to be checked. It is a commonly used data structure in single-cell
        genomics containing high-dimensional data.

    model : pyagingModel
        The pyagingModel of the aging clock of interest. Must contain defined features.

    logger : Logger
        A logger object used for logging information about the process, such as the number
        of missing features.

    indent_level : int, optional
        The indentation level for the logger, by default 2. It controls the formatting
        of the log messages.

    Returns
    -------
    None
        The aligned matrix and missing-feature summaries are stored in place.

    Notes
    -----
    Alongside the missing-feature bookkeeping the function records a boolean mask of the columns
    that came from the input, under ``.uns["{clock_name}_supplied_features_mask"]``. Substituted
    values are the pipeline's own, so :func:`check_feature_ranges` uses the mask to judge only
    what the user actually supplied.

    Masked entries are treated as NaN. A NaN gets the same fallback as an absent column, except
    that there is no zero: without a finite reference or packaged CpG median the cell stays NaN.
    Clocks with ``handles_nan = True`` receive their NaN cells untouched. The share of NaN cells
    among the supplied columns is recorded under ``.uns["{clock_name}_percent_nan_values"]`` and
    any NaN is reported as a ``UserWarning``. Samples whose supplied features are all NaN, or
    whose ``age``/``female`` covariate is NaN, are left unfilled and predicted as NaN by
    :func:`predict_ages_with_model`.

    Raises ``ValueError`` when ``adata.X`` is None or a required ``age``/``female`` covariate is
    not among the features, and ``NameError`` when no feature is present; nothing is written to
    ``adata`` in either case.

    Examples
    --------
    >>> check_features_in_adata(adata, bitage, logger)
    >>> matrix = adata.obsm["X_bitage"]

    """
    _check_masked_view(adata)
    _align_features_into_obsm(adata, model, adata.X, adata.var_names, logger, indent_level)


@progress("Build the cohort feature matrix")
def build_cohort_feature_matrix(
    adata: anndata.AnnData,
    model: pyagingModel,
    frame,
    logger,
    indent_level: int = 2,
) -> None:
    """
    Assemble a cohort-relative clock's feature matrix from its transformed frame.

    A clock declaring ``cohort_transform`` is not scored against ``adata.X``: its
    features live in the space the transform produces (for tAge, cohort-centred
    mouse Entrez columns), so alignment reads that frame instead. Everything else
    -- reference-value substitution for features the transform did not yield, the
    missing-feature bookkeeping, and the supplied-features mask that
    :func:`check_feature_ranges` reads -- is identical to
    :func:`check_features_in_adata`, which is why both share one implementation.

    Parameters
    ----------
    adata : anndata.AnnData
        The object the matrix and the bookkeeping are written to. Its ``.X`` is
        only read by the transform, never here.

    model : pyagingModel
        The clock being aligned.

    frame : pandas.DataFrame
        Samples x transformed-features, in the row order of ``adata``.

    logger : Logger
        A logger object used for logging information about the process.

    indent_level : int, optional
        The indentation level for the logger, by default 2.

    Returns
    -------
    None
        The AnnData object is updated in place.

    Raises
    ------
    ValueError
        If the frame's rows are not the cohort's samples. The matrix is filled
        positionally, so a frame holding different samples -- or the same ones
        under duplicated labels -- would attach one sample's expression to
        another's predicted age, which is worse than not predicting at all. A
        frame that merely orders the same samples differently is reordered to
        match rather than rejected.
    """
    if adata.obs_names.has_duplicates:
        raise ValueError("Matching transformed rows requires unique sample IDs in adata.obs_names.")
    if not frame.index.equals(adata.obs_names):
        if frame.index.has_duplicates or set(frame.index) != set(adata.obs_names):
            message = (
                f"The cohort transform returned {len(frame.index)} rows that are not this cohort's "
                f"{adata.n_obs} samples, so its values cannot be matched to them."
            )
            logger.error(message, indent_level=indent_level + 1)
            raise ValueError(message)
        frame = frame.reindex(adata.obs_names)

    _align_features_into_obsm(adata, model, frame.to_numpy(), frame.columns, logger, indent_level)


@lru_cache(maxsize=1)
def _load_dnam_feature_medians() -> dict[str, float]:
    source = resources.files("pyaging.data").joinpath("dnam_feature_medians.json.gz")
    with source.open("rb") as compressed, gzip.GzipFile(fileobj=compressed) as table:
        return json.load(table)["features"]


def _warn(logger, message: str, indent_level: int) -> None:
    """Report on the display and on Python's warnings channel, which stays
    visible at ``verbose=False`` where the display renders nothing."""
    logger.warning(message, indent_level=indent_level)
    warnings.warn(message, UserWarning, stacklevel=3)


def _uses_dnam_medians(model, features) -> bool:
    """Whether packaged human CpG beta medians may stand in for these features."""
    return (
        model.metadata.get("species") == "Homo sapiens"
        and model.metadata.get("data_type") == "DNA methylation"
        and getattr(model, "use_dnam_median_fallback", True) is not False
        and any(re.fullmatch(r"cg[0-9]{8}", feature) for feature in features)
    )


def _nan_cell_fallbacks(model, features: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Per-feature values for NaN cells: a finite reference, else a packaged
    CpG median for eligible clocks, else NaN. Unlike absent columns there is no
    zero, so a clock that cannot use a NaN still shows it in its prediction."""
    values = np.full(len(features), np.nan)
    if model.reference_values is not None:
        values = np.asarray(model.reference_values, dtype=float)[positions]
        values[~np.isfinite(values)] = np.nan
    unresolved = np.isnan(values)
    if unresolved.any() and _uses_dnam_medians(model, features[unresolved]):
        medians = _load_dnam_feature_medians()
        values[unresolved] = [medians.get(feature, np.nan) for feature in features[unresolved]]
    return values


# Bound the width of temporary copies when gathering or inspecting large assays.
_SCAN_BLOCK_COLUMNS = 4096


def _read_columns(source, indices):
    """Gather just the requested columns, preserving model order and missing data."""
    if indices.size and np.array_equal(indices, np.arange(indices[0], indices[0] + indices.size)):
        values = source[:, indices[0] : indices[0] + indices.size]
    elif (
        isinstance(source, np.ndarray) or sparse.issparse(source) or (CUPY_AVAILABLE and isinstance(source, cp.ndarray))
    ):
        values = source[:, indices]
    else:
        # Backed HDF5 datasets require increasing, unique column indices.
        unique, inverse = np.unique(indices, return_inverse=True)
        values = source[:, unique][:, inverse]
    if sparse.issparse(values):
        return values.toarray()
    if CUPY_AVAILABLE and isinstance(values, cp.ndarray):
        values = cp.asnumpy(values)
    if np.ma.isMaskedArray(values):
        return values.astype(float, copy=False).filled(np.nan)
    return np.asarray(values)


def _copy_supplied_columns(matrix, source, positions, indices):
    if getattr(source, "format", None) == "csr":
        # Column blocks would reread every compressed row for each block on
        # disk. Slice rows first, then densify only the selected features.
        rows_per_block = max(1, (1 << 21) // positions.size)
        for start in range(0, matrix.shape[0], rows_per_block):
            rows = slice(start, start + rows_per_block)
            selected = source[rows, indices] if sparse.issparse(source) else source[rows, :][:, indices]
            matrix[rows, positions] = selected.toarray()
    else:
        for start in range(0, positions.size, _SCAN_BLOCK_COLUMNS):
            block = slice(start, start + _SCAN_BLOCK_COLUMNS)
            matrix[:, positions[block]] = _read_columns(source, indices[block])


def _missing_covariates_message(adata, clock_name: str, covariates: list) -> str:
    message = (
        f"Clock '{clock_name}' requires the per-sample covariate(s) {covariates}, which are not among the "
        "input features. Supply them as numeric feature columns in adata.var_names (age in years, female as "
        "1 or 0) rather than through metadata_cols; they cannot be replaced by a reference value."
    )
    in_obs = [covariate for covariate in covariates if covariate in adata.obs.columns]
    if len(in_obs) == 1:
        message += f" adata.obs has a column named {in_obs[0]!r}; move it into the features."
    elif in_obs:
        message += (
            f" adata.obs has columns named {', '.join(repr(name) for name in in_obs)}; move them into the features."
        )
    return message


def _align_features_into_obsm(adata, model, source_values, source_features, logger, indent_level: int) -> None:
    """Fill ``obsm["X_{clock}"]`` from ``source_values``, one column per model feature.

    Absent columns use model references, then packaged human CpG beta medians
    for eligible clocks, then zero. NaN cells in supplied columns use the same
    fallbacks except zero, unless the clock handles NaN itself; samples with no
    usable data are left unfilled for :func:`predict_ages_with_model` to void.
    Everything is validated before ``adata`` is written to.
    """
    clock_name = model.metadata["clock_name"]

    if source_values is None:
        raise ValueError("adata.X is empty (None); store the feature matrix in adata.X before prediction.")
    if source_features.has_duplicates:
        raise ValueError("Feature names must be unique; aggregate duplicate features before prediction.")
    if not len(model.features):
        raise ValueError("The clock must define at least one feature.")

    # Find indices of matching features among the source's own feature names
    # pandas retains the index's lookup engine, so another clock can reuse it
    # instead of rebuilding a Python dictionary over every input feature.
    feature_names = np.asarray(model.features, dtype=object)
    model_feature_indices = source_features.get_indexer(feature_names)
    missing_features_mask = model_feature_indices == -1
    missing_features = feature_names[missing_features_mask].tolist()
    num_missing_features = len(missing_features)
    percent_missing = 100 * num_missing_features / len(model.features)

    if num_missing_features == len(feature_names):
        message = (
            f"Every single feature out of {len(model.features)} features "
            f"is missing. Please double check the features in the adata object"
            f" actually contain the clock features such as "
            f"{missing_features[:3]}, etc."
        )
        logger.error(message, indent_level=3)
        raise NameError(message)

    missing_covariates = [feature for feature in missing_features if feature in _REQUIRED_COVARIATES]
    if missing_covariates:
        message = _missing_covariates_message(adata, clock_name, missing_covariates)
        logger.error(message, indent_level=indent_level + 1)
        raise ValueError(message)

    # Keep the whole cohort on the host: only inference batches belong on the
    # model's device, otherwise batch_size cannot limit the GPU memory needed.
    matrix = np.empty((adata.n_obs, len(model.features)), order="F")

    existing_features_mask = ~missing_features_mask
    supplied_positions = np.flatnonzero(existing_features_mask)
    _copy_supplied_columns(matrix, source_values, supplied_positions, model_feature_indices[supplied_positions])

    median_count = 0
    if missing_features:
        fill_values = 0
        if model.reference_values is not None:
            fill_values = np.asarray(model.reference_values)[missing_features_mask]
        elif _uses_dnam_medians(model, missing_features):
            medians = _load_dnam_feature_medians()
            fill_values = [medians.get(feature, 0.0) for feature in missing_features]
            median_count = sum(feature in medians for feature in missing_features)
        matrix[:, missing_features_mask] = fill_values

    # A single boolean mask replaces several full-sized floating-point copies.
    # Reference entries for absent columns can themselves be NaN.
    nan_cells = np.isnan(matrix)
    if missing_features:
        nan_cells[:, missing_features_mask] = False
    nan_count = int(nan_cells.sum())
    if nan_count:
        # Samples without usable data are reported by name during inference.
        no_data_rows = nan_cells.sum(axis=1) == supplied_positions.size
        covariates = [i for i, name in enumerate(feature_names) if name in _REQUIRED_COVARIATES]
        if covariates:
            no_data_rows |= nan_cells[:, covariates].any(axis=1)
        nan_cells[no_data_rows] = False
        reported_count = int(nan_cells.sum())
    else:
        reported_count = 0
    if reported_count:
        nan_positions = np.flatnonzero(nan_cells.any(axis=0))
        message = (
            f"{clock_name}: {reported_count} NaN value(s) in {int(nan_cells.any(axis=1).sum())} of {adata.n_obs} "
            f"samples and {nan_positions.size} of {supplied_positions.size} supplied features."
        )
        if getattr(model, "handles_nan", False) is True:
            message += " They were left as NaN for the clock, which handles missing values itself."
        else:
            fallbacks = np.full(len(feature_names), np.nan)
            fallbacks[nan_positions] = _nan_cell_fallbacks(model, feature_names[nan_positions], nan_positions)
            nan_cells[:, np.isnan(fallbacks)] = False
            filled_count = int(nan_cells.sum())
            outcomes = []
            if filled_count:
                np.copyto(matrix, fallbacks, where=nan_cells)
                outcomes.append(
                    f"{filled_count} were filled with the fallback used for absent features (a finite reference "
                    "value, else a packaged CpG median)"
                )
            if reported_count - filled_count:
                outcomes.append(f"{reported_count - filled_count} had no such fallback and were left as NaN")
            message += f" {'; '.join(outcomes)}."
        _warn(logger, message, indent_level + 1)

    if missing_features:
        logger.warning(
            f"{num_missing_features} out of {len(model.features)} features "
            f"({percent_missing:.2f}%) are missing: {missing_features[:3]}, etc.",
            indent_level=indent_level + 1,
        )
        if model.reference_values is not None:
            logger.info(
                f"Using reference feature values for {clock_name}",
                indent_level=indent_level + 1,
            )
        elif median_count:
            logger.info(
                f"Using packaged CpG medians for {median_count} missing features "
                f"and zero for {num_missing_features - median_count}",
                indent_level=indent_level + 1,
            )
        else:
            logger.info(
                "Filling missing features entirely with 0",
                indent_level=indent_level + 1,
            )
    else:
        logger.info(
            "All features are present in adata.var_names.",
            indent_level=indent_level + 1,
        )

    # Warnings may be treated as errors. Publish only a completed alignment.
    adata.obsm[f"X_{clock_name}"] = matrix
    adata.uns[f"{clock_name}_percent_na"] = percent_missing
    adata.uns[f"{clock_name}_missing_features"] = missing_features
    # Columns the input carried; check_feature_ranges judges only these.
    adata.uns[f"{clock_name}_supplied_features_mask"] = existing_features_mask
    adata.uns[f"{clock_name}_percent_nan_values"] = (
        100 * nan_count / (adata.n_obs * supplied_positions.size) if nan_count else 0.0
    )


_MAX_REPORTED_FEATURES = 5


def _describe_range(low: float, high: float) -> str:
    """Phrase a violated range, keeping half-bounded ranges readable."""
    if np.isinf(low):
        return f"above {high:g}"
    if np.isinf(high):
        return f"below {low:g}"
    return f"outside [{low:g}, {high:g}]"


def _supplied_columns(adata: anndata.AnnData, model: pyagingModel, n_features: int) -> np.ndarray:
    """Return the indices of the feature columns that came from the input data.

    :func:`check_features_in_adata` substitutes a reference value, or 0, for every
    feature the input did not carry, so those columns say nothing about the user's
    units. It leaves behind a mask of the columns it did not substitute, which this
    reads. A matrix assembled some other way has no mask, and then every column
    counts as supplied.
    """
    mask = adata.uns.get(f"{model.metadata['clock_name']}_supplied_features_mask")
    if mask is None:
        return np.arange(n_features)
    return np.flatnonzero(np.asarray(mask, dtype=bool))


def _find_offenders(matrix, columns, low, high, original=None):
    """Count out-of-range features and retain details only for the first few."""
    total = 0
    examples = []
    for start in range(0, columns.size, _SCAN_BLOCK_COLUMNS):
        block = columns[start : start + _SCAN_BLOCK_COLUMNS]
        values = _read_columns(matrix, block)
        outside = (values < low[block]) | (values > high[block])
        positions = np.flatnonzero(outside.any(axis=0))
        if original is not None and positions.size:
            # A filled cell can look like a unit error. Recheck candidates
            # against their source, where even a genuine -1 is distinguishable
            # from a sentinel put there by alignment.
            source, names, features = original
            candidates = block[positions]
            indices = names.get_indexer([features[i] for i in candidates])
            if (indices >= 0).all():
                block = candidates
                values = np.asarray(_read_columns(source, indices), dtype=float)
                outside = (values < low[block]) | (values > high[block])
                positions = np.flatnonzero(outside.any(axis=0))
        total += positions.size
        for position in positions[: _MAX_REPORTED_FEATURES - len(examples)]:
            column = values[:, position]
            observed = column[~np.isnan(column)]
            examples.append((block[position], int(outside[:, position].sum()), observed))
    return total, examples


def _samples_without_data(adata: anndata.AnnData, model: pyagingModel, matrix) -> np.ndarray:
    """Mask of the samples whose supplied features are all NaN, or whose
    supplied age/female covariate is NaN.

    Alignment leaves exactly these cells unfilled, so they can be recovered
    from the matrix on every path that calls :func:`predict_ages_with_model`.
    Candidate rows shrink block by block, so a complete cohort costs one
    column read.
    """
    matrix = np.asarray(matrix)
    columns = _supplied_columns(adata, model, matrix.shape[1])
    no_data = np.zeros(matrix.shape[0], dtype=bool)
    if not columns.size:
        return no_data
    rows = np.flatnonzero(np.isnan(matrix[:, columns[0]]))
    for start in range(1, columns.size, _SCAN_BLOCK_COLUMNS):
        if not rows.size:
            break
        block = columns[start : start + _SCAN_BLOCK_COLUMNS]
        rows = rows[np.isnan(matrix[np.ix_(rows, block)]).all(axis=1)]
    no_data[rows] = True
    # A matrix assembled outside alignment may come from a model without features.
    features = getattr(model, "features", None)
    features = [] if features is None else list(features)
    covariates = [features.index(name) for name in sorted(_REQUIRED_COVARIATES) if name in features]
    covariates = [column for column in covariates if column in columns]
    if covariates:
        no_data |= np.isnan(matrix[:, covariates]).any(axis=1)
    return no_data


@progress("Check feature ranges")
def check_feature_ranges(
    adata: anndata.AnnData,
    model: pyagingModel,
    logger,
    indent_level: int = 2,
    *,
    source_frame=None,
) -> None:
    """
    Warn when input values fall outside a feature's plausible range.

    Ranges come from the package-wide registry (per-feature entry, else the
    modality default for the clock's ``data_type``). Out-of-range values usually
    mean wrong units or swapped columns, so this warns and never blocks: the
    data is not inspected for clinical abnormality and is never modified.

    Only the features the input actually carried are judged. Everything else in
    the matrix was put there by :func:`check_features_in_adata`, and several
    clocks use an out-of-range sentinel such as ``-1`` as their reference value,
    so including those columns would report the pipeline's own substitutions as
    if they were the user's data.

    Parameters
    ----------
    adata : anndata.AnnData
        The AnnData object whose ``.obsm["X_{clock_name}"]`` matrix holds the
        clock's feature values, one column per model feature.

    model : pyagingModel
        The pyagingModel of the aging clock of interest. Clocks saved before the
        ``feature_units`` attribute existed are supported.

    logger : Logger
        A logger object used to report the out-of-range features.

    indent_level : int, optional
        The indentation level for the logger, by default 2.

    source_frame : pandas.DataFrame, optional
        For a clock with a cohort transform, the frame used for alignment.
        Otherwise the source of observed values is ``adata.X``.

    Returns
    -------
    None
        Nothing is returned and nothing is modified; the findings are logged.

    Notes
    -----
    NaN values are ignored: missing features are handled by
    :func:`check_features_in_adata`, and should not also be reported here. The
    reported percentage is therefore the share of non-NaN values that fall
    outside the range, and the feature counts are out of the supplied features
    rather than out of all of the clock's features.
    """
    try:
        units, low, high = resolve_feature_bounds(
            model.features,
            getattr(model, "feature_range_data_type", None) or model.metadata.get("data_type"),
            getattr(model, "feature_units", None),
        )
    except Exception as exc:
        # Deliberately broad: one clock whose stored feature_units disagree with its
        # features must not abort predict_age for every user.
        logger.warning(f"Could not resolve feature ranges: {exc}", indent_level=indent_level + 1)
        return

    matrix = adata.obsm[f"X_{model.metadata['clock_name']}"]
    if CUPY_AVAILABLE and isinstance(matrix, cp.ndarray):
        matrix = cp.asnumpy(matrix)
    matrix = np.asarray(matrix, dtype=float)

    columns = _supplied_columns(adata, model, len(units))
    original = None
    if (
        adata.uns.get(f"{model.metadata['clock_name']}_percent_nan_values", 0)
        and getattr(model, "handles_nan", False) is not True
    ):
        if source_frame is not None:
            original = source_frame.to_numpy(), source_frame.columns, model.features
        elif adata.X is not None:
            original = adata.X, adata.var_names, model.features
    total, examples = _find_offenders(matrix, columns, low, high, original)

    if not total:
        logger.info("All feature values are within their expected ranges.", indent_level=indent_level + 1)
        return

    truncated = f" Showing the first {_MAX_REPORTED_FEATURES}." if total > _MAX_REPORTED_FEATURES else ""
    logger.warning(
        f"{total} of {len(columns)} supplied features have values outside their expected range. "
        f"This usually means the data is in different units than the clock expects.{truncated}",
        indent_level=indent_level + 1,
    )
    for index, count, observed in examples:
        unit = f" {units[index]}" if units[index] else ""
        logger.warning(
            f"{model.features[index]}: {100 * count / observed.size:.2f}% of values "
            f"{_describe_range(low[index], high[index])}{unit} "
            f"(observed {observed.min():g} to {observed.max():g})",
            indent_level=indent_level + 2,
        )


def _validate_batch_size(batch_size: int) -> int:
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    # Fixed-width NumPy integers can wrap around in start + batch_size.
    return int(batch_size)


@progress("Predict ages with model")
def predict_ages_with_model(
    adata: anndata.AnnData,
    model: pyagingModel,
    device: str,
    batch_size: int,
    logger,
    indent_level: int = 2,
    progress_callback=None,
) -> torch.Tensor:
    """Predict one value per sample from the aligned clock matrix.

    Parameters
    ----------
    adata : anndata.AnnData
        The aligned matrix is read from ``adata.obsm["X_{clock_name}"]``.

    model : pyagingModel
        The pyagingModel of the aging clock of interest.

    device : str
        Device for inference batches, either 'cpu' or 'cuda'.

    batch_size : int
        Number of samples per prediction batch.

    logger : Logger
        A logger object for logging the progress or any relevant information during the prediction process.

    indent_level : int, optional
        The indentation level for logging messages, by default 2.

    progress_callback : callable, optional
        Receives the completed batch count and total number of batches.

    Returns
    -------
    torch.Tensor
        Predictions in input row order. A sample with no usable data receives NaN.

    Examples
    --------
    >>> model = load_clock("horvath2013")
    >>> check_features_in_adata(adata, model, logger)
    >>> predictions = predict_ages_with_model(adata, model, "cpu", 1024, logger)
    """
    batch_size = _validate_batch_size(batch_size)
    if adata.n_obs == 0:
        raise ValueError("Prediction requires at least one sample.")

    if model.preprocess_name is not None:
        logger.info(
            f"The preprocessing method is {model.preprocess_name}",
            indent_level=indent_level + 1,
        )
    else:
        logger.info("There is no preprocessing necessary", indent_level=indent_level + 1)

    if model.postprocess_name is not None:
        logger.info(
            f"The postprocessing method is {model.postprocess_name}",
            indent_level=indent_level + 1,
        )
    else:
        logger.info("There is no postprocessing necessary", indent_level=indent_level + 1)

    matrix = adata.obsm[f"X_{model.metadata['clock_name']}"]
    # A sample with no usable data would otherwise be predicted from whatever
    # stands in for it, so its prediction is NaN. A per-sample clock never sees
    # it, so it cannot reject a sample it has nothing to say about. Clocks with
    # cohort steps (PAOPAC's scaling) still receive it, as the author's
    # implementation does: dropping it would shift every other prediction.
    no_data = _samples_without_data(adata, model, matrix)
    keeps_cohort = any(
        getattr(model, name, None) is not None for name in ("prepare_cohort_context", "postprocess_cohort")
    )
    usable_rows = None
    if no_data.any():
        names = adata.obs_names[no_data].tolist()
        shown = ", ".join(repr(name) for name in names[:_MAX_REPORTED_FEATURES])
        more = ", ..." if len(names) > _MAX_REPORTED_FEATURES else ""
        _warn(
            logger,
            f"{model.metadata['clock_name']}: {len(names)} {'sample has' if len(names) == 1 else 'samples have'} "
            f"no usable data (every supplied feature NaN, or a NaN age/female covariate) and "
            f"{'is' if len(names) == 1 else 'are'} predicted as NaN: [{shown}{more}].",
            indent_level + 1,
        )
        if no_data.all():
            return torch.full((adata.n_obs, 1), float("nan"), dtype=torch.float64, device=device)
        if not keeps_cohort:
            # Index only the current batch, so one missing sample does not
            # force a second full-sized copy of the cohort onto the host.
            usable_rows = np.flatnonzero(~no_data)
    starts = range(0, matrix.shape[0] if usable_rows is None else len(usable_rows), batch_size)
    predictions = []
    with torch.inference_mode():
        # Rank clocks fill NaNs with a cohort-wide median. Compute that scalar
        # once on the host, rather than deriving a different value per batch.
        # Keep it local to this call so cached models never retain dataset state.
        prepare_context = getattr(model, "prepare_cohort_context", None)
        if prepare_context is not None:
            cohort_context = prepare_context(torch.as_tensor(matrix, dtype=torch.float64, device="cpu")).to(device)
        for index, start in enumerate(starts):
            batch_slice = slice(start, start + batch_size)
            rows = batch_slice if usable_rows is None else usable_rows[batch_slice]
            # In-place preprocessing needs an owned batch. Advanced row
            # indexing already made a copy, whereas a basic slice shares data.
            batch = torch.as_tensor(matrix[rows], dtype=torch.float64).to(device, copy=usable_rows is None)
            prediction = (
                model(batch) if prepare_context is None else model.predict_with_cohort_context(batch, cohort_context)
            )
            predictions.append(prediction)
            if progress_callback is not None:
                progress_callback(index + 1, len(starts))
    predictions = torch.cat(predictions)
    postprocess_cohort = getattr(model, "postprocess_cohort", None)
    if postprocess_cohort is not None:
        # Cohort corrections (e.g. PAOPAC's LOWESS age-bias correction) must
        # see every sample together, independently of the inference batch size.
        with torch.inference_mode():
            predictions = postprocess_cohort(predictions, torch.as_tensor(matrix, dtype=torch.float64, device="cpu"))

    if no_data.any():
        mask = torch.as_tensor(no_data, device=predictions.device)
        # Predictions are inference tensors, which only accept in-place writes in this mode.
        with torch.inference_mode():
            if not keeps_cohort:
                complete = predictions.new_full((adata.n_obs, *predictions.shape[1:]), float("nan"))
                complete[~mask] = predictions
                predictions = complete
            else:
                predictions[mask] = float("nan")
    return predictions


@progress("Add predicted ages and clock metadata to adata")
def add_pred_ages_and_clock_metadata_adata(
    adata: anndata.AnnData,
    model: pyagingModel,
    predicted_ages: torch.Tensor,
    dir: str,
    logger,
    indent_level: int = 2,
) -> None:
    """Store one prediction per sample in ``.obs`` and independent clock metadata in ``.uns``.

    The legacy ``dir`` argument is accepted for compatibility.
    """
    name = model.metadata["clock_name"]
    if predicted_ages.numel() != adata.n_obs or not predicted_ages.ndim or predicted_ages.shape[0] != adata.n_obs:
        raise ValueError(
            f"Clock '{name}' must return one prediction per sample, got shape {tuple(predicted_ages.shape)}."
        )
    metadata = deepcopy(model.metadata)
    adata.obs[name] = predicted_ages.detach().cpu().numpy().reshape(-1)
    adata.uns[f"{name}_metadata"] = metadata


def set_torch_device(logger=None, indent_level: int = 1) -> torch.device:
    """Choose CUDA when available, otherwise CPU, and optionally log the selected device."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if logger is not None:
        logger.info(f"Using device: {device}", indent_level=indent_level)
    return device


def cleanup_clock_memory(model=None, clock_name=None, dir=None, **kwargs) -> None:
    """Release local references, collect garbage and clear PyTorch's CUDA cache.

    References held by the caller must be dropped by the caller. If both
    ``clock_name`` and ``dir`` are given, also try to remove a legacy local
    ``{clock_name}.pt`` file. The Hugging Face cache is left intact.
    """
    del model, kwargs

    if clock_name is not None and dir is not None:
        weights_path = os.path.join(dir, f"{clock_name}.pt")
        try:
            if os.path.exists(weights_path):
                os.remove(weights_path)
        except OSError:
            # Silently ignore file deletion errors to avoid disrupting tests
            pass

    gc.collect()

    torch.cuda.empty_cache()
