# Data credits: `pri36_p3_split.csv`

`pri36_p3_split.csv` is the PRI-36 split manifest for the U2 engineering test
(646 objects). It holds object identifiers, sky-group hashes and split labels
only. It contains no images, spectra, captions or catalogue measurements.

- `provabgs_object_id` holds DESI target IDs (PROVABGS), and
  `legacy_dr10_object_id` holds Legacy Surveys DR10 object IDs.
- The rows come from the AstroPRISM release pinned in
  `docs/experiments/u2_engtest_v1.md`. That release attributes its cross-match
  metadata and source locators to
  [`EiffL/desi_x_ls_aion`](https://huggingface.co/datasets/EiffL/desi_x_ls_aion)
  at revision `57f7c7575260811ea076163bc743787d75b9aa49`, licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Changes: we selected the rows and added the grouping, split and admission
  columns.
- The underlying observations keep the data-use policies and required
  acknowledgements of DESI, PROVABGS and the Legacy Surveys.

The tools in this directory read spectra and captions from that release at run
time. None of that data is stored in this repository.
