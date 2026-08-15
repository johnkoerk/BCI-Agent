import numpy as np
import mne

# Calculate MEAN PSD
def get_band_power(freqs, psd, fmin, fmax) -> None:
    mask = (freqs >= fmin) & (freqs <= fmax)

    if not np.any(mask):
        return 0.0

    return float(np.mean(psd[mask]))

def recommend_preprocessing(report: dict) -> list[dict]:
    recommendations = []
   
    sfreq = report["sampling_frequency"]
    nyquist = report["nyquist_frequency"]

    freqs = report["frequencies"]
    psd = report["mean_psd"]

    #1. High-pass recommendation

    very_low_power = get_band_power(
        freqs,
        psd,
        0.5,
        1.0
    )

    eeg_power = get_band_power(
        freqs,
        psd,
        1.0,
        min(40.0, nyquist - 1)
    )

    if eeg_power > 0:
        low_frequency_ratio = very_low_power / eeg_power
    else:
        low_frequency_ratio = 0

    if low_frequency_ratio > 2:
        recommendations.append({
            "operation": "high_pass",
            "parameter": 1.0,
            "confidence": "high",
            "reason": (
                "Substantial power was detected below 1 Hz relative "
                "to the primary EEG frequency range. This may indicate "
                "slow baseline drift."
            )
        })
    else:
        recommendations.append({
            "operation": "high_pass",
            "parameter": 1.0,
            "confidence": "medium",
            "reason": (
                "A 1 Hz high-pass filter is recommended to reduce "
                "slow baseline drift while preserving conventional EEG activity."
            )
        })

    #2. Low-pass recommendation

    if nyquist > 40:
        recommendations.append({
            "operation": "low_pass",
            "parameter": 40.0,
            "confidence": "high",
            "reason": (
                f"The recording has a Nyquist frequency of {nyquist:.1f} Hz. "
                "For a conventional EEG analysis, limiting the signal to "
                "40 Hz preserves common EEG rhythms while reducing "
                "higher-frequency noise."
            )
        })

    #3. Line-noise recommendation

    if nyquist > 60:
        power_60 = get_band_power(
            freqs,
            psd,
            59.0,
            61.0,
        )

        surrounding_power = (
            get_band_power(freqs, psd, 55.0, 58.0)
            +
            get_band_power(freqs, psd, 62.0, 65.0)
        )

        if surrounding_power > 0:
            line_noise_ratio = power_60 / surrounding_power
        else:
            line_noise_ratio = 0

        if line_noise_ratio > 2:
            recommendations.append({
                "operation": "notch_filter",
                "parameter": 60.0,
                "confidence": "high",
                "reason": (
                    "A spectral peak near 60 Hz is elevated relative "
                    "to neighboring frequencies, suggesting power-line interference."
                )
            })

    #4. Referencing Recommendation

    recommendations.append({
        "operation": "average_reference",
        "parameter": None,
        "confidence": "medium",
        "reason": (
            "Average referencing can reduce dependence on the original "
            "reference electrode and is commonly used for multichannel EEG."
        )
    })

    return recommendations

def apply_recommendations(raw: mne.io.BaseRaw, recommendations: list[dict]) -> tuple[mne.io.BaseRaw, list[str]]:
    processed = raw.copy()

    execution_log = []

    for rec in recommendations:
        operation = rec["operation"]
        parameter = rec["parameter"]

        if operation == "high_pass":
            processed.filter(
                l_freq=parameter,
                h_freq=None,
                verbose=False
            )

            execution_log.append(
                f"Applied high-pass filter at {parameter} Hz"
            )

        elif operation == "low_pass":
            processed.filter(
                l_freq=None,
                h_freq=parameter,
                verbose=False
            )

            execution_log.append(
                f"Applied low-pass filter at {parameter} Hz"
            )

        elif operation == "average_reference":
            processed.set_eeg_reference(
                ref_channels="average",
                verbose=False
            )

            execution_log.append(
                "Applied average EEG reference"
            )

    return processed, execution_log