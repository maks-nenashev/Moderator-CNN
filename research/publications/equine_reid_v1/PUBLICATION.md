# Author publication checklist

This is a prepared candidate, not an already published GitHub release or Zenodo record.
The existing software repository and the study-specific release are separate.
Keep manuscript V6.1.4 scientific text, figures, tables and results unchanged.

1. Inspect the package, its original-code snapshots and numerical files; confirm rights to publish the author's adapter, HAF-derived descriptors and pseudonymized advertisement-derived scores. Pseudonymization is not a legal guarantee. Confirm the repository license and upstream notices; do not apply a blanket permissive license to restricted third-party material. If any artifact cannot be released, remove it and revise the reproducibility scope and checksums; do not claim the same checks will continue to run unchanged.
2. Run `bash reproduce.sh` in a fresh environment. Save the report. Check that the release tree has no images, private paths, third-party weights, source advert files, tokens or local configuration.
3. Put this self-contained directory at `research/publications/equine_reid_v1` in Moderator-CNN on a dedicated branch. Do not merge unrelated production changes, use git add ., or force-push. Preserve existing tracked research data exactly as-is.
4. Commit after review and merge via the normal repository process. Tag the exact merged commit and publish a GitHub Release. Use a Zenodo software deposit for the verified archive if desired; check the chosen artifact license and record version DOI. Never invent a DOI.
5. Check the URL unauthenticated, download the published ZIP and verify its SHA-256 and inner SHA256SUMS. Update the manuscript with the actual public URL or DOI only then. Alternatively upload the verified ZIP as journal Supplementary Information if its editorial system supports it and publication permissions have been confirmed.

## Suggested terminal commands (author's ThinkPad)

Assumes archive was downloaded to ~/Downloads and branch name/tag are not already used.
Do not start if your worktree has unrelated uncommitted changes. Coordinate with your
existing feature/virs-v1 work and main merge; this is a separate publication-only branch.

```bash
cd ~/Moderator-CNN
git status --short --branch
git fetch origin
# Continue only with a clean worktree and after choosing the correct base commit.
git switch -c research/equine-reid-v1 origin/main
mkdir -p research/publications
unzip ~/Downloads/Equine_ReID_Reproducibility_v1.zip -d research/publications
cd research/publications/equine_reid_v1
sha256sum -c SHA256SUMS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash reproduce.sh
cd ~/Moderator-CNN
git add -- research/publications/equine_reid_v1
git diff --cached --stat
git diff --cached --name-only
# Compare staged files with SHA256SUMS; root .gitignore may exclude model/data files.
# If appropriate, force-add ONLY the specifically reviewed missing paths.
# Review the staged files, including licenses and rights, before committing.
git commit -m "Add equine re-identification numerical reproducibility package v1"
git push -u origin research/equine-reid-v1
```

After the publication branch is reviewed and merged, run
`git switch main && git pull --ff-only origin main`; then
`git tag -a equine-reid-v1.0.0 -m "Equine re-identification reproducibility v1.0.0"`
and `git push origin equine-reid-v1.0.0`.
Use the release UI to attach the ZIP and publish it. Do not assume a tag exists
until verified. If main is protected or branch policies differ, use the normal pull request workflow.

## Manuscript wording (only after the release or supplementary file is actually available)

Replace only the final two paragraphs of `Data and code availability` (see
manuscript_availability.tex). Use the actual persistent version URL, not a
moving main branch. If a separate DOI is obtained, replace the GitHub version
URL in the public wording with that study DOI. The original HAF DOI identifies
the dataset, not this study. Do not change any original experiment hashes.
