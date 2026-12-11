# Validation chart

`plot_validation.py` draws a bar chart comparing the validation MAE (in mph)
of the four group models: hourly linear regression, hourly random forest,
LSTM, and CNN-LSTM. Lower bars mean smaller prediction errors.

## How to reproduce

Run everything from the project root. Each model script trains the model,
prints its validation metrics, and saves its validation MAE to
`outputs/validation/<model>.json`. The last command reads those files and
draws the chart.

```bash
python project_Models/linear_regression.py
python project_Models/random_forest.py
python project_Models/lstm.py
python project_Models/cnn_lstm.py
python plot_validation.py
```

The LSTM and CNN-LSTM scripts require PyTorch. Matplotlib is listed in
`requirements.txt`.

The chart is saved to `figures/validation_mae.png`. To save it somewhere else:

```bash
python plot_validation.py --output some/other/path.png
```

## Notes

* The MAE comes from the course evaluator (`starter_code/evaluate_validation.py`),
  which scores only valid sensor windows (`valid_mask == True`) in mph.
* Each model run overwrites that model's previous score, so keep the data and
  validation split the same across runs.
* If a model has not been run yet, it is listed under the chart as "Pending
  results" so a partial comparison is still readable.
* `outputs/` is gitignored, so the score files are local. The finished chart
  in `figures/` is the version committed to the repository.

## Recording a score without re-training

If you already have a final validation MAE, create the score file by hand,
for example `outputs/validation/lstm.json`:

```json
{
  "model": "lstm",
  "split": "validation",
  "mae_mph": 3.1234
}
```

(3.1234 is only a placeholder; use your measured value.) The other valid
model names are `linear_regression`, `random_forest`, and `cnn_lstm`. Use the
validation MAE printed after training, not the training loss or a leaderboard
score, since those measure different things.
