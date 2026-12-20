# Analytics

Utilities for generating training diagnostics and experiment reports inside each `results/<run_name>/` output directory:

- `plotting.py`: Headless Matplotlib plotting functions producing epoch-over-x-axis curves under `plots/` (`loss_curve.png`, `val_mae_curve.png`).
- `reporting.py`: Run directory naming (`default_run_dir`), strict JSON serialization for hyperparameters, validation pass metrics, and epoch history (`run_config.json`), and Markdown test-set result tables (`tables.md`).
