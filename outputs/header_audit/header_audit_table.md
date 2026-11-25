**Table — DICOM header audit** (592 images, 187 patients; species reference = archive folder)

| Field | Present, images | Present, patients | Inconsistent within patient | Contradicts folder / implausible |
|---|---|---|---|---|
| Species, standard fields (Patient Species Description / Code Sequence) | 0/592 (0.0%) | 0/187 (0.0%) | — | — |
| Species, non-standard field (OtherPatientIDs) | 592/592 (100.0%) | 187/187 (100.0%) | 3/187 (1.6%) | images 45/592 (7.6%); patients 18/187 (9.6%) |
| Breed, named (PatientBirthName, allow-listed) | 72/592 (12.2%) | 21/187 (11.2%) | 0/187 (0.0%) | breed of the other species: images 3/592 (0.5%) |
| Breed, mixed / common | 385/592 (65.0%) | 119/187 (63.6%) | — | — |
| Breed, empty, placeholder, or non-breed text (removed) | 135/592 (22.8%) | 47/187 (25.1%) | — | — |
| Body Part Examined (free text) | 592/592 (100.0%) | 187/187 (100.0%) | — | — |
| Region parsed from description text (limbs / spine / trunk / skull) | 546/592 (92.2%) | 184/187 (98.4%) | — | images: limbs 181, spine 153, trunk 148, skull 64; unmappable 46/592 (7.8%) |
| Projection (ViewPosition) | 26/592 (4.4%) | 12/187 (6.4%) | — | holds L/R instead of a projection: 26/26 (100.0%) |
| Projection parsed from description text | 482/592 (81.4%) | — | — | — |
| Laterality (ImageLaterality) | 0/592 (0.0%) | — | — | value 'U' (unknown): 592/592 (100.0%) |
| Body weight (PatientWeight) | 565/592 (95.4%) | 186/187 (99.5%) | 15/187 (8.0%) | cats > 10 kg: images 11/226 (4.9%) |
| Sex (PatientSex) | 446/592 (75.3%) | 139/187 (74.3%) | 4/187 (2.1%) | — |
| Study date (StudyDate) | 592/592 (100.0%) | 187/187 (100.0%) | patients with >1 date: 22/187 (11.8%) | — |
| Acquisition: kVp / ExposureInuAs / ProtocolName | 592/592 (100.0%) / 592/592 (100.0%) / 592/592 (100.0%) | — | — | — |
| Constant across cohort: PatientPosition / pixel spacing | ['HFS'] / ['[0.148, 0.148]'] | — | — | uninformative; not modelled |
