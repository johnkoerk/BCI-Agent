from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np

def inspect_recording(raw: mne.io.BaseRaw) -> dict:
    data = raw.get_data()

    sfreq = float(raw.info["sfreq"])
    nyquist = sfreq / 2

    spectrum = raw.compute_psd(
        fmin=0.5,
        fmax=min(nyquist - 1, 79),
        verbose=False,
    )

    psd, freqs = spectrum.get_data(return_freqs=True)
    mean_psd = np.mean(psd, axis=0)

    return {
        "channels": len(raw.ch_names),
        "sampling_frequency": float(raw.info["sfreq"]),
        "nyquist_frequency": nyquist,
        "duration_seconds": float(raw.times[-1]),
        "samples_per_channel": int(raw.n_times),
        "channel_names": raw.ch_names,

        "minimum_volts": float(np.min(data)),
        "maximum_volts": float(np.max(data)),
        "mean_volts": float(np.mean(data)),
        "standard_deviation_volts": float(np.std(data)),

        "annotations": list(raw.annotations.description),

        "frequencies": freqs,
        "mean_psd": mean_psd,
    }

def create_report(file_name: str, report: dict) -> str:
    return f"""\nEEG RECORDING INSPECTION REPORT

File: {file_name}
Channels: {report["channels"]}
Sampling frequency: {report["sampling_frequency"]:.1f} Hz
Duration: {report["duration_seconds"]:.2f} seconds
Samples per channel: {report["samples_per_channel"]}

Minimum amplitude: {report["minimum_volts"] * 1e6:.2f} µV
Maximum amplitude: {report["maximum_volts"] * 1e6:.2f} µV
Mean amplitude: {report["mean_volts"] * 1e6:.2f} µV
Overall standard deviation: {report["standard_deviation_volts"] * 1e6:.2f} µV

Annotations: {report["annotations"] or "None"}
"""

def save_psd(raw: mne.io.BaseRaw, output_path: Path, title: str) -> None:
    spectrum = raw.compute_psd(fmin=0.5, fmax=79)
    figure = spectrum.plot(show=False)
    figure.suptitle(title)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)