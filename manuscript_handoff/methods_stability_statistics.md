
# Methods: Stability Statistics

Reconstruction slice thickness was standardized to 1.25 mm, 2.5 mm, 5 mm, other, or unknown. Reconstruction kernels were standardized to lung, standard, other, or unknown. The six primary reconstruction settings were 1.25mm_lung, 1.25mm_standard, 2.5mm_lung, 2.5mm_standard, 5mm_lung, and 5mm_standard.

Test/retest labels were inferred only when a patient had exactly two identifiable study dates in the local TCIA date-folder metadata. Patients with one, three, or more dates were marked `SCAN_LABEL_NOT_RELIABLY_INFERRED` and were not forced into test/retest comparisons.

Feature stability was summarized using ICC, CV, Spearman correlation, concordance correlation coefficient, and median absolute percent difference. ICC was computed as a two-way mixed-effects absolute-agreement single-measure model. Features were categorized as highly stable when ICC >= 0.90 and CV < 10%, stable when ICC >= 0.75 and CV < 20%, and unstable when ICC < 0.75 or CV >= 20%. Non-evaluable features retained explicit NA reasons.
