"""Re-execute the notebooks in place so their stored outputs are a fresh run.

For maintainers only. Run from the repository root:

    python3 tools/run_notebooks.py                      # the seven notebooks and the AI session
    python3 tools/run_notebooks.py 5_repeated_windows.ipynb

Two things this script does that a bare "jupyter nbconvert --execute" does not:

1. It points MATPLOTLIBRC at the settings file packaged with matplotlib, so the
   stored charts do not depend on a matplotlibrc installed on the machine. A
   machine-wide file with a higher dpi makes the stored images several times
   larger (several notebooks went over 1 MB on the build machine without this).
2. It joins consecutive pieces of the same printed output. The kernel
   sometimes delivers one print loop in several pieces; the text is the same
   either way, and joining the pieces keeps the stored files stable from one
   run to the next.

The notebooks run offline from data/. Cells tagged "raises-exception" are
deliberate errors; any other error stops the run. The AI session's test reports
show failures on purpose: its files are unfinished until a participant works on
them, so run this on a clean checkout. Two of its cells report on sample files
that the instructor supplies and that are not in this repository. Its stored
outputs come from a run with both files in ai_session/samples/, so if either is
missing the script prints a warning and leaves the AI session as it is. The
assessment brief is not in the list: its code cells are empty stubs and it is
stored unexecuted.
"""

import json
import os
import subprocess
import sys

import matplotlib

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

AI_SESSION = os.path.join("ai_session", "AI_3_delegating_to_an_agent.ipynb")

# Supplied by the instructor. The stored outputs of the AI session need both.
SAMPLE_FILES = [
    os.path.join("ai_session", "samples", "profit_taking_good.py"),
    os.path.join("ai_session", "samples", "profit_taking_sells_everything.py"),
]

NOTEBOOKS = [
    "1_time_series_pandas.ipynb",
    "2_signal_backtest.ipynb",
    "3_momentum_evidence.ipynb",
    "4_cross_sectional_momentum.ipynb",
    "5_repeated_windows.ipynb",
    "6_costs_and_performance.ipynb",
    "7_alpha_beta_and_the_2009_crash.ipynb",
    AI_SESSION,
]


def join_stream_outputs(path):
    """Merge consecutive stream outputs of the same name in every code cell."""
    with open(path, encoding="utf-8") as handle:
        notebook = json.load(handle)
    changed = False
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        joined = []
        for output in cell.get("outputs", []):
            previous = joined[-1] if joined else None
            if (previous is not None
                    and output["output_type"] == "stream"
                    and previous["output_type"] == "stream"
                    and previous["name"] == output["name"]):
                text = "".join(previous["text"]) + "".join(output["text"])
                previous["text"] = text.splitlines(keepends=True)
                changed = True
            else:
                joined.append(output)
        cell["outputs"] = joined
    if changed:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(notebook, handle, indent=1, ensure_ascii=False)
            handle.write("\n")
    return changed


def run_notebook(path):
    environment = dict(os.environ)
    environment["MATPLOTLIBRC"] = os.path.join(matplotlib.get_data_path(), "matplotlibrc")
    command = [
        sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
        "--inplace", "--ExecutePreprocessor.record_timing=False",
        "--ExecutePreprocessor.timeout=900", path,
    ]
    subprocess.run(command, cwd=REPO_ROOT, env=environment, check=True)
    join_stream_outputs(os.path.join(REPO_ROOT, path))


def missing_samples():
    """Return the instructor's sample files that are not in place."""
    return [path for path in SAMPLE_FILES if not os.path.exists(os.path.join(REPO_ROOT, path))]


def main():
    notebooks = sys.argv[1:] or NOTEBOOKS
    executed = 0
    for path in notebooks:
        is_ai_session = os.path.basename(path) == os.path.basename(AI_SESSION)
        if is_ai_session and missing_samples():
            print(f"WARNING: skipped {path}. Its stored outputs need these files, which are missing:")
            for sample in missing_samples():
                print(f"    {sample}")
            continue
        print(f"Executing {path}")
        run_notebook(path)
        executed += 1
    print(f"Done: {executed} notebook(s) executed with matplotlib's packaged settings.")


if __name__ == "__main__":
    main()
