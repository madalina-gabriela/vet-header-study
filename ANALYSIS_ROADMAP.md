# Analize manuscris — ordine și scop

## Principiu

- **Originale:** `vet_dataset` — **doar citire**, niciodată rescrise.
- **Lucru:** `vet_dataset_anon` — copie de-identificată (foldere `pt_*` / `im_*`, antete curățate).
- **Hartă inversă:** `private/anon_dicom_mapping.json` — rămâne pe calculatorul meu și nu intră în depozit.

## Cu ce începem (recomandat)

| Pas | Test | Scop |
|-----|------|------|
| **0** | — | Rulezi `prepare_anonymous_cohort.py` → cohortă de lucru sigură. |
| **1** | Audit antet (Tabel) | Documentezi lacuna metadata (specie 0/592, ViewPosition 4%, etc.) pe cohorta anon. |
| **2** | 5-fold CV pe 187 pacienți | Predicții **out-of-fold** pentru toți pacienții — **baza** pentru risc, calibrare, baseline. |
| **3** | Baseline antet vs pixeli | Răspuns la „învățăm scurtături din protocol / rasă?” |
| **4–5** | Risc–acoperire + calibrare | Pe OOF, prag din val, intervale Clopper–Pearson. |
| **6** | Degradări | Robusteză pe test (sau subset). |

**Scopul etapelor 0–2:** un singur „adevăr” de predicții anonime, reproductibile, pe care stau restul afirmațiilor din articol.

## Comenzi

```bash
# 0 — o dată (~10 GB, câteva minute)
python prepare_anonymous_cohort.py --overwrite

# Analize viitoare
python train_vet_classifier.py --data_root vet_dataset_anon \
  --splits_file vet_dataset_anon/splits_patient_seed42.json ...
```