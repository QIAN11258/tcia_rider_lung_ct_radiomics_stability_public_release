# European Radiology Experimental study-flow figure contract

## Core conclusion

The clinical and phantom cohorts each retained a complete 3-algorithm × 3-run design, passed cohort-specific integrity gates, and entered separate lesion-level analyses.

## Figure specification

- **Archetype:** schematic-led composite.
- **Role:** establish the study design and unit of inference before the quantitative results.
- **Target:** European Radiology Experimental, Figure 1.
- **Backend:** Python with matplotlib only.
- **Final size:** 180 mm × 132 mm, suitable for double-column display.
- **Exports:** editable SVG and PDF, 600-dpi TIFF, and PNG preview.
- **Palette:** clinical blue, phantom orange, and neutral gray processing nodes on white.

## Evidence map

- **Source node:** public QIN-LungCT-Seg resource with three source-labeled algorithms and three repeat runs per lesion.
- **Primary clinical branch:** 10 QIN LUNG CT lesions plus 10 LIDC-IDRI lesions, yielding 20 complete lesion matrices and 180 SEG masks.
- **Technical stress-test branch:** 12 Lung Phantom lesions, yielding 12 complete lesion matrices and 108 SEG masks.
- **Integrity gates:** matched CT–SEG geometry and 107 extracted original radiomic features for every mask; phantom masks additionally require exact independent decoding.
- **Inference nodes:** lesion-paired variance decomposition within each cohort, with lesions as bootstrap units and no cohort pooling.

## Source traceability

- Cohort, lesion, mask, algorithm, run, feature, and bootstrap counts are read from the immutable analysis manifest.
- Complete-design status is verified against the lesion design-audit table before drawing.
- The figure contains no inferential statistics or representative clinical images.

## Reviewer risks and controls

- The phantom branch must be labeled a technical stress-test, never external clinical validation.
- The 288 masks must not appear to be independent statistical samples.
- The flow must show that clinical and phantom cohorts remain separate throughout inference.
- Algorithm labels represent dataset provenance and must not imply named vendors or accuracy ranking.
