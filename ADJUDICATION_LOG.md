# Label adjudication log

**Completed:** 2026-11-24, before any cross-validated training (see PREREGISTRATION.md).

- **Cases:** 18 patients (49 images) whose header species (`OtherPatientIDs`) disagreed with the
  archive folder, either entirely (15) or for some of their images (3).
- **Reviewer:** a veterinarian who had not seen any model output.
- **Material:** original DICOM images for every case; the clinical record was consulted for some
  cases but not all, and which cases was not recorded. The case sheet listed both the folder
  species and the header species, and the header was visible in the DICOM viewer, so the
  reviewer was blinded to model outputs but not to the two conflicting labels.
- **Order:** cases shuffled with a fixed seed and reviewed in sheet order (A01–A18); no case
  order or annotation derived from models.
- **Process:** one reviewer working alone, no consensus step; duration not recorded.
- **Equivocal answers:** for two patients the first answers were "indeterminate/dog" and
  "dog/indeterminate"; asked for a single value, the same veterinarian chose Indeterminate and
  Dog respectively. No one else made or changed a decision.
- **Blind audit:** performed by the same veterinarian (PREREGISTRATION.md, Amendments 1–3).

| Outcome | Patients |
|---|---|
| Header species correct (folder label changed) | 12 |
| Folder species correct | 4 (3 of them with mixed header values) |
| Indeterminate (excluded from the primary analysis) | 2 |

Primary analysis: 185 patients with adjudicated labels. Sensitivity analysis: 187 patients with
the original folder labels.

The case-level sheet contains identifying paths and is kept outside the repository.
