# Release: after every completed task

The project owner's rule: every finished task ends with a new patch version, pushed.

1. **Bump the patch version** (e.g. 1.2.61 → 1.2.62) in all five places:
   - `hass_camera_ocr/config.yaml`: `version:`
   - `hass_camera_ocr/app/config.py`: `VERSION`, which the add-on reports at runtime
   - `custom_components/hass_camera_ocr/manifest.json`: `"version"`
   - `README.md`: the badge `version-X.Y.Z-blue` and its `alt="Version X.Y.Z"`
   - `hass_camera_ocr/CHANGELOG.md`: a new section at the top
2. **Write the changelog entry.**
   - Format: `## [X.Y.Z] - YYYY`, then `### Added` / `### Changed` / `### Fixed`.
   - Say what changed for the user and why, not only the file names.
3. **Update the diagrams** in `docs/diagrams/*.mermaid` when the architecture or data flow changed. Regenerate the PNGs:
   ```bash
   cd docs/diagrams
   npx -y @mermaid-js/mermaid-cli -i architecture.mermaid -o architecture.png -b transparent -s 3
   npx -y @mermaid-js/mermaid-cli -i data-flow.mermaid -o data-flow.png -b transparent -s 3
   npx -y @mermaid-js/mermaid-cli -i component-diagram.mermaid -o component-diagram.png -b transparent -s 3
   ```
   When the UI changes, update the screenshots in `docs/images/`. Update `README.md` / `hass_camera_ocr/DOCS.md` when features or configuration change.
4. **Run both test suites** (see `testing.md`).
5. **Commit and push to `master`.**
   - Message: `<summary> (vX.Y.Z)`, ending with the `Co-Authored-By:` trailer for the model in use.
   - CI then builds and publishes the add-on images for all five architectures.

`scripts/bump-version.ps1 -Message "..."` does steps 1 and 5 in one go: it updates the five files, adds a one-line changelog entry, then runs `git add -A`, `git commit` and `git push`. Because it commits right away, do the steps by hand when the changelog needs more than one line.
