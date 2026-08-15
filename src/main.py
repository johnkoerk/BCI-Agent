import preprocessor as pp
from recommender import recommend_preprocessing, apply_recommendations
from validator import validate_preprocessing

from pathlib import Path

import mne

EDF_PATH = Path("data/S001/S001R01.edf")
OUTPUT_DIR = Path("output")

def main() -> None:
    if not EDF_PATH.exists():
        raise FileNotFoundError(f"EDF file not found: {EDF_PATH.resolve()}")

    OUTPUT_DIR.mkdir(exist_ok=True)

    raw = mne.io.read_raw_edf(EDF_PATH, preload=True)

    ## Inspector Phase
    report_data = pp.inspect_recording(raw)

    ## Recommender Phase
    recommendations = recommend_preprocessing(report_data)
    print("\nPREPROCESSING RECOMMENDATIONS")
    for rec in recommendations:
        print(f"\nOperation: {rec['operation']}")
        print(f"Parameter: {rec['parameter']}")
        print(f"Confidence: {rec['confidence']}")
        print(f"Reason: {rec['reason']}")

    ## Executor Phase
    processed, execution_log = apply_recommendations(raw, recommendations)
    print("\nPREPROCESSING EXECUTION\n")
    for execution in execution_log:
        print(execution)

    ## Validator Phase
    validations = validate_preprocessing(
        raw,
        processed,
        recommendations
    )
    print("\nVALIDATION RESULTS")
    for operation, result in validations.items():
        print(f"\nOperation: {operation}")
        print(f"    Before: {result['before']}")
        print(f"    After: {result['after']}")
        print(f"    Reduction: {result['reduction_percent']:.2f}%")
        print(f"    Evaluation: {result['evaluation']}")
   
    ## Save report and psd's to separate file
    report_text = pp.create_report(EDF_PATH.name, report_data)

    print(report_text)
    (OUTPUT_DIR / "inspection_report.txt").write_text(
        report_text,
        encoding="utf-8",
    )

    pp.save_psd(
        raw,
        OUTPUT_DIR / "raw_psd.png",
        "Raw EEG Power Spectral Density"
    )

    pp.save_psd(
        processed,
        OUTPUT_DIR / "filtered_psd.png",
        "Filtered EEG Power Spectral Density",
    )

    print("Saved inspection report and PSD plots to the output folder.")

    processed.plot(
        duration=10,
        n_channels=20,
        title="Filtered EEG",
        block=True,
    )

if __name__ == "__main__":
    main()