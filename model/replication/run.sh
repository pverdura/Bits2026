#!/bin/sh
# Rebuild results. Usage: ./run.sh final | evidence | papers | all   (default: final)
#   final     fit the two final need models and write the app's model (reports/app/model.js)   ~1 min
#   evidence  every analysis cited in reports/proposal.html and reports/bias_checks.html          ~10 min
#   papers    replications of the published papers and our first start models                   ~15 min
# Results go to replication/results/. XGBoost needs an OpenMP library; the one bundled with scikit-learn is used.
set -e
cd "$(dirname "$0")"
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/../.venv/lib/python3.13/site-packages/sklearn/.dylibs"
PY=../.venv/bin/python

final() {
  $PY final/export_app_model.py
  $PY final/patient_types.py
}

evidence() {
  # event choice and inputs
  $PY evidence/need_niv.py
  $PY evidence/need_tube.py
  $PY evidence/need_simple_events.py
  $PY evidence/need_all_items.py
  $PY evidence/need_vs_procedure.py
  $PY evidence/slide26_checks.py
  $PY evidence/slope_window.py
  $PY evidence/which_first.py
  $PY evidence/vs_doctor_rule.py
  $PY evidence/vs_clinical_criteria.py
  # patients and age
  $PY evidence/need_niv_expanded.py
  $PY evidence/no_age.py
  # biases
  $PY evidence/censoring.py
  $PY evidence/censoring_dropout_check.py
  $PY evidence/representativeness.py
  $PY evidence/representativeness.py --site
  $PY evidence/pseudo_temporal.py
  $PY evidence/need_niv_meds.py
  $PY evidence/tube_meds.py
  # earlier model comparisons
  $PY evidence/flexible_model.py
  $PY evidence/two_stage.py
}

papers() {
  $PY papers/paper1_weinreich.py
  $PY papers/paper2_delgado.py
  $PY papers/improved_model.py
  $PY papers/paper3_ackrivo.py
  $PY papers/paper4_lizio.py
  $PY evidence/proposed_models.py
}

case "${1:-final}" in
  final) final ;;
  evidence) evidence ;;
  papers) papers ;;
  all) final; evidence; papers ;;
  *) echo "usage: $0 final | evidence | papers | all"; exit 1 ;;
esac
