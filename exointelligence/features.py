"""Candidate-conditioned photometry features; no disposition is accepted here."""
import numpy as np
from astropy.io import fits
from wotan import flatten

BTJD_ZERO = 2457000.0
# Lightkurve 2.6.0 TessQualityFlags.DEFAULT_BITMASK, frozen to product policy.
QUALITY_MASK = 17087
SCALAR_COLUMNS = [
    "period_days", "duration_hours", "depth", "scatter", "depth_snr",
    "observed_transits", "odd_even_sigma", "secondary_sigma", "centroid_shift",
    "crowdsap", "in_transit_count", "local_coverage", "global_coverage",
]


def btjd(time, reference, timesys):
    """Convert explicit BJD_TDB reference to BTJD without double subtraction."""
    if timesys.upper() != "TDB" or not np.isfinite(reference):
        raise ValueError("Expected explicit barycentric TDB time reference")
    return np.asarray(time, dtype=float) + (reference - BTJD_ZERO)


def phase_fold(time, period, epoch):
    if not np.isfinite([period, epoch]).all() or period <= 0:
        raise ValueError("Invalid ephemeris")
    return ((time - epoch + period / 2) % period) / period - 0.5


def transit_indices(time, period, epoch, duration, minimum_points):
    if not 0 < duration < period:
        raise ValueError("Invalid transit duration")
    phase = phase_fold(time, period, epoch)
    inside = np.abs(phase) <= duration / (2 * period)
    cycles = np.rint((time - epoch) / period).astype(np.int64)
    numbers, counts = np.unique(cycles[inside], return_counts=True)
    observed = numbers[counts >= minimum_points]
    return inside, cycles, observed


def binned_view(phase, flux, bins, half_width):
    edges = np.linspace(-half_width, half_width, bins + 1)
    values = np.zeros(bins, dtype=np.float32)
    occupancy = np.zeros(bins, dtype=np.float32)
    index = np.searchsorted(edges, phase, side="right") - 1
    for i in range(bins):
        selected = flux[index == i]
        if len(selected):
            values[i] = np.median(selected - 1)
            occupancy[i] = 1
    return np.stack([values, occupancy])


def robust_scatter(values):
    return 1.4826 * np.median(np.abs(values - np.median(values)))


def verify_fits_bytes(path, hdus):
    """Verify each serialized HDU's FITS ones-complement checksum.

    Astropy can reject valid CHECKSUM-only HDUs when DATASUM is absent.
    Verify the complete on-disk HDU, including padding, instead.
    """
    raw = path.read_bytes()
    for hdu in hdus:
        if "CHECKSUM" not in hdu.header:
            raise ValueError("Missing FITS CHECKSUM")
        info = hdu.fileinfo()
        end = info["datLoc"] + info["datSpan"]
        if end > len(raw):
            raise ValueError("Truncated FITS HDU")
        words = np.frombuffer(raw[info["hdrLoc"]:end], dtype=">u4")
        total = int(words.sum(dtype=np.uint64))
        while total >> 32:
            total = (total & 0xffffffff) + (total >> 32)
        if total != 0xffffffff:
            raise ValueError(f"Invalid FITS checksum: {hdu.name}")


def read_photometry(path, target, sector, quality_mask=QUALITY_MASK):
    from pathlib import Path
    path = Path(path)
    with fits.open(path, memmap=False) as hdus:
        verify_fits_bytes(path, hdus)
        primary, header = hdus[0].header, hdus[1].header
        if primary.get("TICID") != target or primary.get("SECTOR") != sector:
            raise ValueError("FITS target/sector mismatch")
        if primary.get("TELESCOP") != "TESS" or header.get("TIMEREF") != "SOLARSYSTEM":
            raise ValueError("Expected TESS barycentric observations")
        if header.get("TIMEUNIT") != "d" or not np.isclose(header.get("TIMEDEL", 0), 2 / 1440):
            raise ValueError("Expected two-minute cadence in days")
        if "BJDREFI" not in header or "BJDREFF" not in header:
            raise ValueError("Missing BJD reference")
        data = hdus[1].data
        time = btjd(data["TIME"], header["BJDREFI"] + header["BJDREFF"], header["TIMESYS"])
        flux = np.asarray(data["PDCSAP_FLUX"], dtype=float)
        err = np.asarray(data["PDCSAP_FLUX_ERR"], dtype=float)
        good = np.isfinite(time) & np.isfinite(flux) & np.isfinite(err) & (err > 0)
        good &= (data["QUALITY"] & quality_mask) == 0
        order = np.argsort(time[good])
        time, flux, err = time[good][order], flux[good][order], err[good][order]
        if np.any(np.diff(time) <= 0):
            raise ValueError("Duplicate or unordered cadence")
        col = np.asarray(data["MOM_CENTR1"], dtype=float)[good][order]
        row = np.asarray(data["MOM_CENTR2"], dtype=float)[good][order]
        meta = {"ra": float(primary["RA_OBJ"]), "dec": float(primary["DEC_OBJ"]),
                "crowdsap": float(header.get("CROWDSAP", np.nan)),
                "procver": primary["PROCVER"], "n_raw": len(data)}
    return time, flux, err, col, row, meta


def extract(path, target, sector, period, duration, epoch, config):
    time, flux, err, col, row, meta = read_photometry(path, target, sector, config["quality_mask"])
    if len(time) < config["min_good_cadences"]:
        raise ValueError("Insufficient good cadences")
    if not np.isfinite([period, duration, epoch]).all() or not 0 < duration < period:
        raise ValueError("Invalid TCE ephemeris")
    if abs(epoch - np.median(time)) > 5000:
        raise ValueError("TCE epoch not in BTJD")
    mask, _, _ = transit_indices(time, period, epoch, duration * 1.5,
                                 config["min_points_per_transit"])
    normalization = np.median(flux[~mask])
    if not np.isfinite(normalization) or normalization <= 0:
        raise ValueError("Invalid out-of-transit normalization")
    flux, err = flux / normalization, err / normalization
    flat, trend = flatten(time, flux, method="biweight", window_length=max(config["detrend_min_window_days"], config["detrend_duration_multiplier"] * duration),
                          break_tolerance=0.5, return_trend=True, mask=mask)
    valid = np.isfinite(flat) & np.isfinite(trend) & (trend > 0)
    time, flat, err, col, row = (v[valid] for v in (time, flat, err / trend, col, row))
    if len(time) < config["min_good_cadences"]:
        raise ValueError("Insufficient detrended cadences")
    phase = phase_fold(time, period, epoch)
    inside, cycles, observed = transit_indices(time, period, epoch, duration,
                                                config["min_points_per_transit"])
    if len(observed) < config["min_observed_transits"]:
        raise ValueError("Insufficient observed transits")
    outside = np.abs(phase) > duration / period
    if outside.sum() < 50:
        raise ValueError("Insufficient out-of-transit cadences")
    baseline = np.median(flat[outside])
    scatter = robust_scatter(flat[outside])
    if not np.isfinite(baseline) or baseline <= 0 or scatter <= 0:
        raise ValueError("Invalid continuum or scatter")
    flat, err, scatter = flat / baseline, err / baseline, scatter / baseline
    depth = 1 - np.median(flat[inside])
    # A white-noise depth significance proxy, not TLS/MES/FAP.
    noise = max(scatter, np.median(err[outside]))
    depth_snr = depth * np.sqrt(inside.sum()) / noise
    depths = np.array([1 - np.median(flat[inside & (cycles == n)]) for n in observed])
    odd, even = depths[observed % 2 == 1], depths[observed % 2 == 0]
    odd_even = np.nan
    if min(len(odd), len(even)) >= 2:
        uncertainty = np.sqrt(odd.var(ddof=1) / len(odd) + even.var(ddof=1) / len(even))
        if uncertainty > 0:
            odd_even = abs(odd.mean() - even.mean()) / uncertainty
    secondary = np.abs(phase) >= 0.5 - duration / (2 * period)
    secondary_sigma = ((1 - np.median(flat[secondary])) * np.sqrt(secondary.sum()) / noise
                       if secondary.sum() >= 3 else np.nan)
    centroids = []
    for coordinate in (col, row):
        finite = np.isfinite(coordinate)
        if (finite & inside).sum() >= 3 and (finite & outside).sum() >= 10:
            # Remove slow position variations with the same physical time scale.
            centroid_flat, centroid_trend = flatten(time[finite], coordinate[finite],
                method="biweight", window_length=max(config["detrend_min_window_days"], config["detrend_duration_multiplier"] * duration),
                break_tolerance=0.5, return_trend=True, mask=inside[finite])
            residual = coordinate[finite] - centroid_trend
            in_values = residual[inside[finite] & np.isfinite(residual)]
            out_values = residual[outside[finite] & np.isfinite(residual)]
            if len(in_values) >= 3 and len(out_values) >= 10:
                centroids.append(np.median(in_values) - np.median(out_values))
    shift = np.linalg.norm(centroids) if len(centroids) == 2 else np.nan
    global_view = binned_view(phase, flat, config["global_bins"], 0.5)
    local_view = binned_view(phase, flat, config["local_bins"],
                             min(0.5, config["local_half_durations"] * duration / period))
    scalar = dict(zip(SCALAR_COLUMNS, [
        period, duration * 24, depth, scatter, depth_snr, len(observed),
        odd_even, secondary_sigma, shift, meta["crowdsap"], inside.sum(),
        local_view[1].mean(), global_view[1].mean(),
    ]))
    meta.update(n_good=len(time), first_btjd=float(time[0]), last_btjd=float(time[-1]))
    return scalar, global_view, local_view, meta


def physical_score(frame):
    """Fixed heuristic for ranking detected events, using observed diagnostics."""
    significance = np.maximum(frame.depth_snr.to_numpy(), 0)
    # Missing vetoes provide no affirmative evidence; penalty is neutral.
    odd_even = np.nan_to_num(frame.odd_even_sigma.to_numpy(), nan=0)
    secondary = np.nan_to_num(frame.secondary_sigma.to_numpy(), nan=0)
    return np.log1p(significance) - np.log1p(np.maximum(odd_even, 0)) - np.log1p(np.maximum(secondary, 0))


def period_epoch_match(injected_period, injected_epoch, duration, found_period, found_epoch):
    """Future blind-search recovery criterion, separate from vetting verdict."""
    if not np.isfinite([injected_period, injected_epoch, duration, found_period, found_epoch]).all():
        return False
    if min(injected_period, duration, found_period) <= 0:
        return False
    epoch_error = abs(phase_fold(np.array([found_epoch]), injected_period, injected_epoch)[0]) * injected_period
    return abs(found_period / injected_period - 1) <= 0.01 and epoch_error <= duration / 2
