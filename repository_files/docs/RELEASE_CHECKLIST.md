# Public-release checklist

Complete these checks before creating the tagged `v1.0.0` release or minting a DOI.

- [x] Repository visibility is public.
- [x] Author name, affiliation, and corresponding-author email are present in the manuscript.
- [x] `CITATION.cff` identifies the author and public repository URL.
- [x] Manuscript title, target journal, and figure numbering are aligned across the repository.
- [x] Device schematics are included as Figure 1; generated figures are numbered 2–7 and S1.
- [ ] Confirm that the repository manuscript is byte-for-byte the final version intended for submission.
- [ ] Restore the Methods disclosure for research-process ChatGPT use and align its wording with the acknowledgment.
- [ ] Replace “Supporting Information” with “supplementary material” in the AI disclosure.
- [ ] State all funding, or explicitly confirm that there was no funding, consistently in the manuscript and submission portal.
- [ ] Confirm rights and attribution for the device schematics adapted from the dissertation.
- [ ] Deposit the raw spectral archive in a public repository, or record a truthful reason for request-only access.
- [ ] Resolve or explicitly accept the documented 20-layer master-summary mismatch.
- [ ] Run `python scripts/validate_release.py` and `python -m unittest discover -s tests -v` from a clean clone.
- [ ] Confirm that no proprietary Lumerical files, credentials, or institutional secrets are present.
- [ ] Create the GitHub release `v1.0.0`.
- [ ] Archive `v1.0.0` in Zenodo or another DOI-issuing repository and add the software DOI to `CITATION.cff` and the manuscript.
- [ ] Add the article DOI, year, volume, and pages after publication.
