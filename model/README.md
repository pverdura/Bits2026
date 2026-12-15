# Models de necessitat de gastrostomia i VNI

Els models que fa servir el dashboard i el codi per entrenar-los. Les xifres de la pàgina «El model» (`/model`)
surten d'aquí.

## Què hi ha

| Fitxer | Què és |
|---|---|
| `reports/app/model.js` | **Els tres models ajustats** (coeficients, mitjanes, límits, medianes): necessitat de gastrostomia (`tube`), necessitat de VNI (`niv`) i quina arriba primer (`first`). Generat per `export_app_model.py`; no s'edita a mà. |
| `reports/app/engine.js` | **Motor de prediccions**: calcula les variables a partir de les visites d'un pacient i aplica els models. Funciona al navegador i a Node. |
| `replication/alsneed/` | Codi compartit: lectura de PRO-ACT (`data.py`), variables i cohorts (`cohort.py`, `tube.py`, `niv.py`), el model de riscos competitius mes a mes (`model.py`), les entrades finals (`final.py`), censura (`censoring.py`). |
| `replication/final/export_app_model.py` | Entrena els tres models amb totes les dades i escriu `model.js`. |
| `replication/final/patient_types.py` | Tria pacients representatius de PRO-ACT i calcula les prediccions de cada visita amb `engine.js` (genera el `patients.json` del dashboard). |
| `replication/evidence/slide26_checks.py` | Validació dels models finals: AUROC i C-index a 12 mesos (gastrostomia 0,79 / 0,77; VNI 0,85 / 0,81). |
| `replication/evidence/which_first.py` | Model conjunt «quina arriba primer» i comparació amb els models separats (AUROC 0,79 contra 0,75). |
| `replication/evidence/vs_doctor_rule.py` | Comparació amb la regla de la línia recta (4–5 mesos d'error menys). |
| `replication/evidence/` (la resta) | Una anàlisi per cada decisió del model i cada comprovació de biaix: definició dels esdeveniments (`need_*.py`), finestra del pendent, criteris clínics, censura i abandonaments, edat, medicació, representativitat i validació pseudo-temporal per assajos. |
| `replication/papers/` | Replicació dels models publicats (Weinreich, Delgado, Ackrivo, Lizio) sobre PRO-ACT i el nostre primer model millorat. |
| `replication/run.sh` | Ho torna a calcular tot: `./run.sh final`, `evidence`, `papers` o `all`. Els resultats van a `replication/results/` (fora del repositori). |

## Els models, en resum

- **Gastrostomia:** necessitat = pes un 10% o més per sota del primer pes. 9 variables.
- **VNI:** necessitat = FVC per sota del 50% de l'esperat (pacients amb l'ALSFRS-R revisada que no porten VNI). 7 variables.
- **Quina arriba primer:** les 14 variables dels dos models; quatre resultats cada mes (gastrostomia primer, VNI primer, èxitus, res).
- Tots tres: regressió logística multinomial mes a mes (riscos competitius en temps discret, fins a 24 mesos), rellotge
  des dels primers símptomes, sense edat ni medicació. Entrenats amb PRO-ACT a les visites dels mesos 0, 3, 6, 9 i 12.

## Com tornar a entrenar

Cal tenir les dades de PRO-ACT (no són al repositori: acord d'ús de dades).

```sh
cd model
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt
# copia els CSV de PRO-ACT (F_PROACT_*.csv) a model/data/proact/
cd replication
../.venv/bin/python final/export_app_model.py      # -> ../reports/app/model.js (~2 min)
../.venv/bin/python final/patient_types.py         # -> results/patient_types.json (és el patients.json del dashboard)
../.venv/bin/python evidence/slide26_checks.py     # validació (-> results/)
```

## Què no hi ha, i per què

Dades de PRO-ACT i tot el que conté pacients reals: `data/`, `replication/results/`, `reports/app/patients.js` i
`reports/app/check_cases.json` (exemples de pacients per comprovar que `engine.js` dona el mateix que Python). Són al
`.gitignore`; demaneu-los a l'equip. `model.js` només té paràmetres del model i resums (medianes i percentils).
