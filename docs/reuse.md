<!--
SPDX-FileCopyrightText: ONNX Project Contributors
SPDX-License-Identifier: Apache-2.0
-->

# REUSE licensing audit

ONNXMLTools uses [REUSE](https://reuse.software/) to audit file-level copyright
and license information. **The repository is not yet REUSE-compliant.**
The audit runs on pull requests, pushes to `main`, and manual workflow dispatches.
It reports unresolved metadata or audit errors as a warning and in the job
summary, without failing the job. A successful job does not establish compliance.
Installing the tooling and checking the new audit files remain blocking steps.

The initial setup adds the existing Apache-2.0 license text under `LICENSES/`,
package metadata in `REUSE.toml`, and SPDX headers on the new audit files. It does
not assign copyright holders or licenses to existing files. Existing notices
remain unchanged.

## Run locally

From the repository root, with Python 3.11 or later:

```bash
python -m pip install -r requirements-lint.txt
python -m reuse lint
```

The local command returns a nonzero exit code while findings remain. To check a
file after reviewing and recording its metadata, use
`python -m reuse lint-file path/to/file`.

## Provenance review

Resolve the following before making the repository-wide lint check blocking:

- **Source and configuration files:** many Python files already declare
  `Apache-2.0` but lack REUSE-readable copyright information. Preserve existing
  authorship notices and verify attribution before adding SPDX headers or
  narrowly scoped `REUSE.toml` annotations. Do not assign a blanket license to
  all files just to clear the audit.
- **Datasets:** review `tests/sparkml/data/` and `tests/h2o/airlines.csv` against
  their upstream sources. The UCI pages for
  [Adult](https://archive.ics.uci.edu/dataset/2/adult) and
  [Iris](https://archive.ics.uci.edu/dataset/53/iris) state CC BY 4.0; identify the
  exact local derivatives and record their attribution and modifications.
  Spark sample fixtures also need their original sources and applicable notices
  checked; presence in an Apache-licensed code repository alone does not establish
  the terms of an imported dataset.
- **Images:** the [existing image notice](../tests/sparkml/data/images/origin/license.txt)
  records CC0 for JPEGs and a CC BY-SA source for a multi-channel image.
  [PR #605](https://github.com/onnx/onnxmltools/pull/605) subsequently replaced
  image fixtures. Reconcile those notices with the retained files and their
  partitioned copies before annotating them. Check the provenance of the logo
  under `docs/` separately.
- **Serialized model fixtures:** trace the models and pickles under
  `tests/baseline/models/`, `tests/coreml/`, `tests/data/`, `tests/lightgbm/`,
  `tests/utils/models/`, and `tests/xgboost/` to their generating code and data.
  A contribution's code license does not by itself establish the provenance of
  every bundled asset.

For each reviewed file, retain upstream notices, add the correct SPDX copyright
and license information, and add any required license texts under `LICENSES/`.
Use an adjacent `.license` file or a specific `REUSE.toml` entry when the file
cannot contain comments. Record source links and any applicable attribution or
notice requirements alongside third-party metadata.

Once the provenance review is complete and `python -m reuse lint` passes, remove
the warning-only wrapper from `.github/workflows/reuse.yml`. Branch protection
can then require that check. Keep its noncompliant status explicit until then.
