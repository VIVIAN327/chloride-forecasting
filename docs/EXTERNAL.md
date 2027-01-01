# Model sources for the four-method comparison

The full training driver uses two upstream PyTorch implementations. The authors recorded the source files at the following commits. The table links to those commits. `config/upstream_sources.json` gives the raw source URLs, byte counts, SHA-256 digests and use of each file in this study.

|Method|Repository|Commit|
|---|---|---|
|iDiffTransformer|[jfmjfm/DIFFTransformer_WQ](https://github.com/jfmjfm/DIFFTransformer_WQ/tree/a8f571e439175d13a62d5713e72853a872e8d098)|`a8f571e439175d13a62d5713e72853a872e8d098`|
|WaterQualityDL|[yueyue118/WaterQualityDL](https://github.com/yueyue118/WaterQualityDL/tree/70e9ead43dca3fd98807087f95ba9c8af377afbf)|`70e9ead43dca3fd98807087f95ba9c8af377afbf`|

## Recreate the study modules

1. Obtain the two source trees at the indicated commits under their applicable terms. A source archive for each commit or a local directory containing the nine files marked `yes` in the JSON inventory is sufficient. Preserve relative paths and original file bytes, including line endings. The inventory also records one unused file, `mask_strategy.py`, for provenance. The two model trees and station observations remain separate from this release.
2. Use a private working copy created with `study.py stage`. In the command below replace IDIFF_ROOT and WQDL_ROOT with the paths to the two source trees. The first must contain `src/model/iDiffTransformer.py` and the second must contain `model.py`.
3. Run the first command from the private directory with Python 3.10 or later. It requires only the standard library and works offline. The second command is an optional CPU test with the analysis and PyTorch dependencies in `environments/`.

```text
python -B prepare_external.py --idiff IDIFF_ROOT --wqdl WQDL_ROOT
python -B check_adapters.py --external
```

The preparation script checks nine original files against the archived digests before parsing their definitions. It constructs the ten modules used under `reference/vendor/`, isolates package imports and creates three empty package markers. It checks the structure of every selected class or function against its source. Both attention implementations use the same masking utility from DIFFTransformer_WQ. The script leaves the upstream trees unchanged and preserves any existing files with different contents. It does not execute upstream code.

The ten generated modules, three markers and the included study helper `reference/src/scalar_meteorology.py` match the 14 file digests in `config/external_modules.json`. The generated definitions omit the original training and demonstration entry points. The study helper evaluates the scalar post-normalization branch of the WaterQualityDL forecast model using the final normalization bias. Its shape checks limit the reduction to the single-layer, one-dimensional case. The pretraining stage uses the reconstruction model.

The study interfaces in `work/causal_model/model_adapters.py` supply the input dimensions, projection layers and station targets. The optional CPU check uses artificial inputs to exercise the two forecast models, reconstruction and encoder transfer, together with a small XGBoost fit. For full training, use the verified station matrix and the instructions in README.md.

## Byte-verified retrieval option

The original WaterQualityDL download endpoint returned HTTP 404 during packaging. The [archived fork](https://github.com/gomalhunzai/WaterQualityDL_datascarse/tree/70e9ead43dca3fd98807087f95ba9c8af377afbf) retains that commit. After reviewing the relevant terms, run `python -B obtain_sources.py --wq-mirror` from the private stage to retrieve the five original iDiffTransformer files and the four matching WaterQualityDL files. Omit the flag to try both original repositories. The script loads only the selected files into `upstream/idiff` and `upstream/wqdl`. It checks every size and SHA-256 digest before installation. Pass those two paths to the preparation command above. Existing matching sources are reused.

Keep upstream licenses and notices with your private source trees and check any proposed reuse with the rights holders. The preparation interface is specific to the pinned versions. If a digest fails, recover a matching authorized copy. Do not suppress the check or use a different implementation to report an exact reproduction.
