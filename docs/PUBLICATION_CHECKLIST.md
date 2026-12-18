# Public release checklist

The root `LICENSE` applies the MIT License to original TASSEA contributions. It does not grant rights to third-party code or data bundled in this project.

Before switching a GitHub repository to public:

- [ ] Obtain or confirm permission to redistribute the included DHG-Bench source snapshot. The upstream GitHub root currently lists no license file.
- [ ] Confirm which portions of `llmHG` and benchmark integration code are original TASSEA work versus derived from upstream components; retain notices and license boundaries.
- [ ] Keep benchmark datasets, pretrained model weights, local embedding caches, API requests/responses, and logits outside the repository unless each item is separately cleared for redistribution.
- [ ] Add dataset/model/API attribution and access instructions where their terms require them.
- [x] Add the requested MIT license for original TASSEA contributions. Do not represent it as licensing third-party components.
- [ ] Review `release_manifest.json` and `config/external_artifact_checksums.json` after the final package changes.
- [ ] Run `python scripts/verify_release_inputs.py` against the authorized reproduction archive before claiming full rerun readiness.

The package is technically structured for GitHub, but redistribution of the vendored upstream benchmark snapshot still requires permission or replacement with a separately obtained dependency. The original experiment outputs remain stored outside this standalone copy and were not modified by release preparation.
