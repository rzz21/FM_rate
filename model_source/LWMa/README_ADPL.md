# LWM-ADPL

LWM-ADPL keeps LWM-ADP's normalized two-dimensional angle-delay Sin-Cos
positional encoding and normalized learnable real/imag type embedding, while
replacing the convolutional patch projection with the original LWM-style
linear projection.

For the default 4 x 4 patches, each patch is flattened to 16 values and passed
through `Linear(16, 64)`. The embedding is then computed as:

```text
LayerNorm(token_embedding + 0.5 * normalized_2d_position
                          + 0.1 * normalized_real_imag_type)
```

The token order remains `[CLS, real patches..., imag patches...]`. Real and
imaginary patches at the same angle-delay coordinate share the same spatial
encoding. The CLS token receives neither a spatial nor a real/imag type term.

Run pretraining from this directory so relative cache paths remain local:

```bash
cd /home/zhizhen/lwm_adpl
python pretraining.py --n-sc 32 --n-sc-cut 32
```

Checkpoints are written under `/home/zhizhen/lwm_adpl/checkpoints/adpl_*`.
Existing ADP checkpoints are not directly load-compatible with ADPL because
the patch projection parameterization differs.


## True-grid pretraining sampling (2026-10-03)

`pretraining.py` accepts `--use-true-grid-sampling`.  The default remains the
legacy rectangular `uniform_sampling` path.  With the flag enabled, DeepMIMO's
scenario grid metadata is preserved; in particular, all 181- and 361-user rows
in `O1_3p5` are retained before `LoS != -1` cleaning.  True-grid checkpoints
use the `_true_grid` directory suffix, for example
`checkpoints/adpl_rms_n_sc128_true_grid/last.pth`.  True-grid cache keys are
separate, while legacy cache names are unchanged.

Example:

```bash
cd /home/zhizhen
/home/zhizhen/miniconda3/envs/lwm_dmv3_env/bin/python /home/zhizhen/lwm_adpl/pretraining.py \
  --normalize-channel-rms --n-sc 128 --n-sc-cut 32 --use-true-grid-sampling
```
