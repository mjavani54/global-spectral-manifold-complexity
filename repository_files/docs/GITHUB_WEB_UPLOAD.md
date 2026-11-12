# Updating the existing GitHub repository

Repository: `https://github.com/mjavani54/global-spectral-manifold-complexity`

## Recommended local-git method

1. Download and unzip the repository-update package.
2. Open Terminal in the unzipped package directory.
3. Run the included updater, replacing the example path with the path to your local clone:

   ```bash
   python3 apply_update.py /path/to/global-spectral-manifold-complexity
   ```

4. In the repository clone, review and validate the update:

   ```bash
   git status
   python3 scripts/validate_release.py
   python3 -m unittest discover -s tests -v
   ```

5. Commit and push all additions, modifications, renames, and deletions:

   ```bash
   git add -A
   git commit -m "Update repository for Journal of Optics submission"
   git push origin main
   ```

## GitHub-website method

If you do not use a local clone, upload the contents of `repository_files/` to the matching paths in the existing repository. Then delete the obsolete files listed in `DELETE_THESE_FILES.txt`. GitHub's web interface may not infer renames, so verify every filename in `figures/` and `manuscript/` manually.

## After the files are updated

- Confirm that the README names *Journal of Optics* and uses the manuscript title containing “tracks”.
- Confirm that the figure directory runs from `figure1_device_schematics` through `figure7_dnn_capacity_curves`, plus Figure S1.
- Confirm that the old Optics Express manuscript is gone.
- Create the GitHub tag and release `v1.0.0` only after `scripts/validate_release.py` passes.
- Archive the tagged release in Zenodo or another DOI-issuing repository and add the DOI to `CITATION.cff` and the manuscript data-availability statement.
