# Journal of Optics GitHub repository update

This package updates the existing repository:

`https://github.com/mjavani54/global-spectral-manifold-complexity`

It corrects the journal and manuscript title, replaces the obsolete Optics Express manuscript, adds the device schematics as Figure 1, shifts the other main-text figures to Figures 2–7, aligns all figure-generation scripts, repairs clean-clone validation, and refreshes the release manifest.

## Recommended installation

Use a local clone of the repository. From the unzipped package directory, run:

```bash
python3 apply_update.py /path/to/global-spectral-manifold-complexity
```

Then validate the updated clone:

```bash
cd /path/to/global-spectral-manifold-complexity
python3 scripts/validate_release.py
python3 -m unittest discover -s tests -v
git status
```

Expected validation summary:

```text
cases: 9
learning_rows: 54
capacity_rows: 45
figure_pairs: 8
status: passed
```

Commit and push all additions, modifications, renames, and deletions:

```bash
git add -A
git commit -m "Update repository for Journal of Optics submission"
git push origin main
```

## GitHub website alternative

Upload the contents of `repository_files/` to the matching paths in the existing repository, then manually delete every path in `DELETE_THESE_FILES.txt`. Do not upload the outer package directory into the repository.

## Release step

After validation passes, create a GitHub release using tag `v1.0.0`, title it **v1.0.0 – Journal of Optics reproducibility release**, and do not mark it as a pre-release. Use `RELEASE_NOTES_v1.0.0.md` as the release description. Then connect the repository to Zenodo and archive the tagged release to obtain a DOI.

## Important manuscript note

The package contains the latest manuscript supplied on 5 November 2026. It does not silently alter its scientific prose. Before journal submission and before freezing the DOI archive, restore the Methods disclosure for research-process ChatGPT use, replace “Supporting Information” with “supplementary material,” and regenerate the review PDF. After that final edit, replace `manuscript/Journal_of_Optics_Manuscript.docx` in the repository and rebuild `release_manifest.json`.
