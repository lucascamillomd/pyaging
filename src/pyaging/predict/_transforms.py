import numpy as np
import torch


def scale(x, scaler):
    """
    Scales the input data using the provided scaler.
    """
    # Apply the scaling transformation to the NumPy array
    x_scaled = scaler.transform(x)

    return x_scaled


def scale_with_gold_standard(x, column_means, column_stds):
    """
    Scales the input data per column given means and standard deviations.
    """
    # Ensure column_stds is a numpy array
    column_stds = np.array(column_stds)

    # Avoid division by zero in case of a column with constant value
    column_stds[np.abs(column_stds) < 10e-10] = 1

    x_scaled = (x - column_means) / column_stds
    return x_scaled


def scale_row(x, x_overlap):
    """
    Scales the input data per row with mean 0 and std 1.
    """
    row_means = np.mean(x_overlap, axis=1, keepdims=True)
    row_stds = np.std(x_overlap, axis=1, keepdims=True)

    # Avoid division by zero in case of a row with constant value
    row_stds[row_stds == 0] = 1

    x_scaled = (x - row_means) / row_stds
    return x_scaled


def binarize(x):
    """
    Binarizes an array based on the median of each row, excluding zeros.
    """

    binarized = np.array(x, copy=True)
    for i, row in enumerate(binarized):
        non_zero_elements = row[row != 0]
        # An all-zero row has no median and nothing in it exceeds one.
        binarized[i] = row > np.median(non_zero_elements) if non_zero_elements.size else 0

    return binarized


def tpm_norm_log1p(x, lengths):
    """
    Normalize an array of counts to TPM (Transcripts Per Million) then
    transforms with log1p.
    """
    # Normalize by length
    tpm = 1000 * (x / lengths)

    # Scale to TPM (Transcripts Per Million)
    tpm = 1e6 * (tpm / tpm.sum(axis=1, keepdims=True))

    tpm_log1p = np.log1p(tpm)

    return tpm_log1p


def quantile_normalize_with_gold_standard(x, gold_standard_means):
    """
    Apply quantile normalization on x using gold standard means.

    Ties follow ``preprocessCore::normalize.quantiles.use.target``: a tie group
    spanning sorted positions i..j (0-based) has rank ``(i + j + 2) / 2`` and
    takes the mean of the two targets either side of a half rank, else the
    target at the rank. NaN entries stay NaN; the rest of their row is ranked
    against the full-length target.
    """
    sorted_gold_standard = np.sort(gold_standard_means)
    dtype = np.result_type(x.dtype, sorted_gold_standard.dtype)
    if not np.issubdtype(dtype, np.inexact):
        dtype = np.float64  # Even integer targets can have fractional midpoints.
    quantile_indices = np.round(np.linspace(0, len(sorted_gold_standard) - 1, x.shape[1])).astype(int)
    targets = sorted_gold_standard[quantile_indices].astype(dtype, copy=False)

    # Rank the original values so casting large integers cannot create false ties.
    order = np.argsort(x, axis=1)
    sorted_values = np.take_along_axis(x, order, axis=1)
    ties = sorted_values[:, 1:] == sorted_values[:, :-1]
    values = targets
    if ties.any():
        positions = np.arange(x.shape[1])
        starts = np.ones(order.shape, dtype=bool)
        starts[:, 1:] = ~ties
        ends = np.ones(order.shape, dtype=bool)
        ends[:, :-1] = ~ties
        first = np.maximum.accumulate(np.where(starts, positions, 0), axis=1)
        last = np.minimum.accumulate(np.where(ends, positions, x.shape[1] - 1)[:, ::-1], axis=1)[:, ::-1]
        # Index 2*i is target i; index 2*i + 1 is its midpoint with target i+1.
        ranks = np.empty(2 * len(targets) - 1, dtype=dtype)
        ranks[::2] = targets
        left, right = targets[:-1], targets[1:]
        # Halve large targets before adding, and small targets afterwards to
        # preserve subnormal values. Integer-rank targets need no arithmetic.
        scale = np.where(np.maximum(np.abs(left), np.abs(right)) > np.finfo(dtype).max / 2, 0.5, 1.0)
        with np.errstate(invalid="ignore"):
            ranks[1::2] = (left * scale + right * scale) * (0.5 / scale)
        values = ranks[first + last]

    result = np.empty_like(x, dtype=dtype)
    np.put_along_axis(result, order, values, axis=1)
    result[np.isnan(x)] = np.nan
    return result


def mortality_to_phenoage_saopaulo(x, m_n, m_d, ba_n, ba_d, ba_i):
    """
    Applies a convertion from a CDF of the mortality score from a Gompertz
    distribution to phenotypic age, using constants supplied by the caller.

    Levine's 2018 PhenoAge hardcodes its published constants. A refit of that
    model fits its own mortality-to-age constants alongside its coefficients,
    so they are passed in rather than baked in.

    Parameters
    ----------
    x : torch.Tensor
        The linear predictor, one value per sample.

    m_n, m_d : torch.Tensor
        Numerator and denominator of the Gompertz mortality exponent.

    ba_n, ba_d, ba_i : torch.Tensor
        Scale, rate, and intercept converting mortality back to years.

    Returns
    -------
    torch.Tensor
        Phenotypic age in years.
    """
    # log(1 - mortality) is m_n * exp(x) / m_d. Work in log space
    # so the intermediate mortality cannot round to zero or one.
    return (x + torch.log(ba_n * m_n / m_d)) / ba_d + ba_i


# Lowest C-reactive protein ``PhenoAge`` will take the natural log of, in mg/dL. Its
# clamp is the only CRP transform that needs a floor, and the value matches the registry
# floor in data/feature_ranges.json so that anything the clamp touches has already been
# reported by check_feature_ranges.
PHENOAGE_CRP_FLOOR_MG_DL = 0.01


def crp_index(features):
    """Locate the C-reactive protein column, or explain why there is not one.

    pyaging 0.5.0 renamed this feature from ``log_crp`` and moved the log into the
    clock, so 0.5.0 code cannot run a weight file built before it.

    Raises
    ------
    ValueError
        If ``features`` has no ``c_reactive_protein`` entry.
    """
    try:
        return features.index("c_reactive_protein")
    except ValueError:
        pass
    legacy = " Its features call it 'log_crp', the name pyaging used before 0.5.0." if "log_crp" in features else ""
    raise ValueError(
        "This clock has no 'c_reactive_protein' feature, so its C-reactive protein transform "
        f"cannot be applied.{legacy} Weights built before pyaging 0.5.0 do not work with "
        "pyaging 0.5.0 or later. Unset PYAGING_DATA_REVISION, or pin it to v0.5.0 or a later "
        "tag, to download weights that match the installed version; pin pyaging itself to "
        "<0.5.0 to keep using the older weights."
    )


def log1p_crp(features, x):
    """Apply BioAge's ``lncrp`` transform to the C-reactive protein column alone.

    BioAge fits ``lncrp`` against ``log1p(CRP in mg/dL)``, not the natural log
    ``PhenoAge`` uses, so every clock ported from that package shares this
    transform; users supply the raw measurement so one column can feed clocks
    that log it differently.

    Notes
    -----
    CRP is not floored. ``log1p`` is finite everywhere it is defined, and
    ``log1p(0) == 0`` is a point BioAge's own fitted preimage includes, so a
    below-detection reading coded as ``0``, a constant imputer, or an absent
    column all pass through as the reference scores them. Only a value at or
    below ``-1`` mg/dL is outside the domain, and that is not a measurement;
    those samples become ``NaN`` so they surface in the output instead of
    carrying a value the clock made up for them.
    """
    index = crp_index(features)
    crp = x[:, index : index + 1]
    crp = torch.where(crp > -1, crp, torch.nan)
    return torch.cat([x[:, :index], torch.log1p(crp), x[:, index + 1 :]], dim=1)
