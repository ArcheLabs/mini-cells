"""Final Gate B recheck of the repaired public SDK. Carries Bridge and Restore."""
import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gate_a import historical_record, write_json
from gate_b import multicell, operation
from multicell_isolation import GATE_B

FORMAT = "minicells.sdk.multicell-recovery.v1"
RESULTS = "88d05f8945e508104b68f150ebfe660bfdcd2a86"
ARTIFACT = "artifacts/experiments/minicells-sdk-multicell-isolation-dbbf06d09054/"
ISOLATION = {
    "decision": dict(commit=RESULTS, path=ARTIFACT + "decision.json", bytes=508,
                     sha256="5faa0791d2ae90a27d43e768b2c4fd57d545fc5fcc7485043a9bd4d1fd98ebc3"),
    "summary": dict(commit=RESULTS, path=ARTIFACT + "combined-comparison.json", bytes=4148,
                    sha256="f47ba5fdaf170b5ac57eff0d8e556e1495b91458c38b4801b78aac4343ad4e0b"),
}
VARIANT = "residual-historical-public"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    result = dict(format=FORMAT, status="BLOCKED_MULTICELL_REGRESSION",
                  source_commit=os.getenv("SDK_CLOSURE_SOURCE_COMMIT"),
                  diagnostic_completed=False, scientific_status="DEVELOPMENT_ONLY",
                  gates=dict(A="PASS", B="INCOMPLETE", C="WAIT_GATE_B"))
    try:
        for name in ("dataset-manifest.json", "environment-manifest.json"):
            (out / name).write_bytes((HERE / name).read_bytes())
        phase_f = historical_record(ISOLATION["decision"])
        controlled = historical_record(ISOLATION["summary"])
        prior = historical_record(GATE_B["summary"])
        if (phase_f["status"] != "CONTROLLED_EFFECTS_AVAILABLE_FOR_REVIEW"
                or not controlled["current_on_frozen_cells_matches_prior_counts"]
                or not controlled["meets_frozen_floors"][VARIANT]
                or not all(prior["results"][name]["passed"] for name in ("bridge", "restore"))):
            raise ValueError("Frozen isolation or earlier Gate B evidence is incomplete")
        write_json(out / "prior-evidence.json", dict(isolation=ISOLATION, gate_b=GATE_B,
                   bridge=prior["results"]["bridge"], restore=prior["results"]["restore"]))
        measurement = operation("recovery", lambda mc: multicell(mc, out), out, args.scratch)
        write_json(out / "summary.json", measurement)
        if measurement["scorer"] != "routed_relative_residual_norm":
            raise RuntimeError("Final recheck did not use the repaired public scoring profile")
        passed = measurement["passed"]
        result.update(status="MEMORY_REGRESSION_PASS" if passed else "BLOCKED_MULTICELL_REGRESSION",
                      diagnostic_completed=True,
                      diagnosis="All frozen floors met." if passed else "At least one frozen floor was missed.")
        result["gates"].update(B="PASS" if passed else "FAIL",
                               C="READY_FOR_SEPARATE_QUALITY_GATE" if passed else "WAIT_GATE_B")
    except Exception as exc:
        result["diagnosis"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(out / "decision.json", result)


if __name__ == "__main__":
    main()
