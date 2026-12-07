# Label adjudication log

**Completed:** 2026-11-24, before any cross-validated training (see PREREGISTRATION.md).

- **Cases:** 18 patients (49 images) whose header species (`OtherPatientIDs`) disagreed with the
  archive folder, either entirely (15) or for some of their images (3).
- **Adjudicator:** the first author. Model outputs were not used.
- **Material:** original DICOM images for every case; the clinical record was consulted for some
  cases but not all, and which cases was not recorded. The case sheet listed both the folder
  species and the header species, and the header was visible in the DICOM viewer, so the
  adjudicator was blinded to model outputs but not to the two conflicting labels.
- **Order:** cases shuffled with a fixed seed and reviewed in sheet order (A01–A18); no case
  order or annotation derived from models.
- **Process:** the first author working alone, no consensus step; duration not recorded.
- **Equivocal answers:** for two patients the first answers were "indeterminate/dog" and
  "dog/indeterminate"; asked for a single value, the first author chose Indeterminate and
  Dog respectively. No one else made or changed a decision.
- **Separate review:** after this adjudication, a veterinarian re-reviewed the cases from the
  images only. The counts below did not change. The later blind audit is a different sample
  (PREREGISTRATION.md).

| Outcome | Patients |
|---|---|
| Header species correct (folder label changed) | 12 |
| Folder species correct | 4 (3 of them with mixed header values) |
| Indeterminate (excluded from the primary analysis) | 2 |

Primary analysis: 185 patients with adjudicated labels. Sensitivity analysis: 187 patients with
the original folder labels.

The case-level sheet contains identifying paths and is kept outside the repository.
