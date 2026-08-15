import numpy as np
import mne


# Calculate INTEGRATED PSD
def get_band_power(raw, fmin, fmax):
    spectrum = raw.compute_psd(
        fmin=fmin,
        fmax=fmax,
        verbose=False
    )


    psd, freqs = spectrum.get_data(
        return_freqs=True
    )


    mean_psd = psd.mean(axis=0)


    return float(
        np.trapezoid(
            mean_psd,
            freqs
        )
    )


def calculate_reduction(before, after):
    if before == 0:
        return 0.0


    return (
        (before - after)
        / before
    ) * 100


def evaluate_reduction(reduction_percent):
    if reduction_percent >= 70:
        return "Strong reduction"


    if reduction_percent >= 30:
        return "Moderate reduction"


    if reduction_percent > 0:
        return "Weak reduction"
   
    return "No reduction detected"


def build_result(before, after):
    reduction = calculate_reduction(before, after)


    return {
        "before": before,
        "after": after,
        "reduction_percent": reduction,
        "evaluation": evaluate_reduction(
            reduction
        )
    }


def validate_preprocessing(raw: mne.io.BaseRaw, processed: mne.io.BaseRaw, recommendations: list[dict]) -> list[dict]:
    results = {}


    operations = {
        rec["operation"] for rec in recommendations
    }


    nyquist = (
        raw.info["sfreq"] / 2
    )


    if "high_pass" in operations:
        raw_low = get_band_power(
            raw,
            0.5,
            1.0,
        )


        processed_low = get_band_power(
            processed,
            0.5,
            1.0,
        )


        results["high_pass"] = build_result(
            raw_low,
            processed_low,
        )


    if "low_pass" in operations and nyquist > 45:
        high_max = min(nyquist - 1, 79)


        raw_high = get_band_power(
            raw,
            45.0,
            high_max,
        )


        processed_high = get_band_power(
            processed,
            45.0,
            high_max,
        )


        results["low_pass"] = build_result(
            raw_high,
            processed_high,
        )


    if "notch_filter" in operations and nyquist > 61:
        raw_line_noise = get_band_power(
            raw,
            59.0,
            61.0,
        )


        processed_line_noise = get_band_power(
            processed,
            59.0,
            61.0,
        )


        results["notch_filter"] = build_result(
            raw_line_noise,
            processed_line_noise,
        )


    return results