# v1.0.0 – Journal of Optics reproducibility release

This release accompanies the manuscript **“Global spectral manifold complexity tracks neural-surrogate learning difficulty across nanophotonic datasets,”** prepared for submission to *Journal of Optics*.

## Included

- analysis and neural-surrogate training code;
- frozen aggregate geometry, learning-curve, capacity, and robustness results;
- source-data audit outputs;
- final manuscript figures in PNG and PDF formats;
- the current Journal of Optics manuscript; and
- reproducibility, data-dictionary, and known-limitations documentation.

## Scope

The frozen outputs support manuscript-level numerical verification and figure regeneration. Full recomputation requires the original spectral archive, which is not committed. The repository also documents unavailable historical per-seed logs, missing original Lumerical project internals, grating-coordinate ambiguity, and the small 20-layer master-summary discrepancy.

## Validation

Run:

```bash
python3 scripts/validate_release.py
python3 -m unittest discover -s tests -v
```

The expected release contains nine documented cases, 54 learning-curve summary rows, 45 capacity-curve summary rows, and eight PNG/PDF figure pairs.
