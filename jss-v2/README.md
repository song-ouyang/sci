# Batched LLM service checks

Offline replay from this directory with Python 3 and scikit-learn 1.9.1

    python3 -m unittest test_gate
    python3 audit.py
    python3 score.py

The first two commands test the gate, replay hydraulic schedules and inject digit classifier faults. The third uses saved Wine responses only. Counts for absent categories are zero. The schema comparator and the complete-triplet rule for voting and unanimity were specified after inspection. plan.json is a local record, not an external preregistration. experiment.py documents collection only. Do not run it for replay. Live collection requires requests, credentials and potentially paid calls.

Wine data adapted as labelled examples and evaluation prompts from S. Aeberhard and M. Forina (1992), UCI Wine, https://doi.org/10.24432/C5PC7J under https://creativecommons.org/licenses/by/4.0/ via sklearn. Hydraulic input tables derive from the earlier qrei-2026-09-30 snapshot. No author manuscript is included in this update.
