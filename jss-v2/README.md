# Batched LLM service checks

Offline replay from this directory with Python 3 and scikit-learn 1.9.1

    python3 -m unittest test_gate
    python3 audit.py
    python3 score.py

The first two commands test the gate, replay hydraulic schedules and inject digit classifier faults. The third uses saved Wine responses only. Counts for absent categories are zero. The schema comparator and the complete-triplet rule for voting and unanimity were specified after inspection. plan.json is a local record, not an external preregistration. experiment.py documents collection only. Do not run it for replay. Live collection requires requests, credentials and potentially paid calls.

Wine data adapted as labelled examples and evaluation prompts from S. Aeberhard and M. Forina (1992), UCI Wine, https://doi.org/10.24432/C5PC7J under https://creativecommons.org/licenses/by/4.0/ via sklearn. Hydraulic input tables derive from the earlier qrei-2026-09-30 snapshot. No author manuscript is included in this update.

## Additional retrospective schedule comparison

    python3 matched.py
    python3 -m unittest test_gate test_replay

The second schedule family permutes a multiset of actions across three chronological blocks separately for each arm. A zero consumes three attempts and withholds all 18 targets. Positive values select the specified attempt. The family matches requests and releases within each arm and includes the observed allocation. The exercise describes scheduling sensitivity conditional on the recorded outcomes. It is not a significance test. In matched.json each window lists arm, chronological block, three reference verdicts, three concentration verdicts, reference and concentration actions, and three target-correct counts in dispatch order. The unit tests also enumerate action assignments by brute force, compare scores to policy_cases.csv and verify all wine verdicts. Run from this folder. No network access is needed for these scripts.

To regenerate Figure 1 from these records, install Matplotlib (tested on 3.11.2) and run python3 plot_trace.py. The figure is computed directly from matched.json and the Wine responses. The asterisks flag disagreements after a shared acceptance.
