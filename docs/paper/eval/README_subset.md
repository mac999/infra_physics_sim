# Redistributable corpus subset

`corpus_eval_subset.json` is the 17 models from the full 27-model corpus that
are byte-identical to public, redistributable sources (buildingSMART
IFC4.3.x-sample-models, Sample-Test-Files, and the Duplex/Infra/Building
samples redistributed in mac999/convert_bim_to_pcd). Shared fields match
`corpus_eval.json` exactly for these models.

Unlike the full result file, each entry here also records
`coord_max_post_off_m` and `ulp_mm_off`, so the error/ULP ratio reported in the
paper can be recomputed directly as `vmax_mm_off / ulp_mm_off`. Over the 16
geometry-bearing models the ratio is 0.46-0.67 (mean 0.55), below one ULP, as
round-to-nearest quantization requires.

The remaining 10 models (vendor terrain samples, a large railway alignment, and
two internal test files) are not redistributable here; the headline corpus
totals in the paper are over all 27 and can be recomputed from
`corpus_eval.json`.
