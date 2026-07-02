---
title: Personality Classifier
emoji: 🧠
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Personality Classifier

Predicts whether a person is an **Introvert** or an **Extrovert** from seven
behavioral survey features (time spent alone, stage fear, social-event
attendance, going outside, feeling drained after socializing, friends-circle
size, and post frequency). The model is served as a small FastAPI app packaged
as a Docker container.

**Live API:** https://scythe410-personality-classifier.hf.space
(`GET /health`, `POST /predict`, interactive docs at `/docs`)

## What the model does

The shipped model is a **depth-2 decision tree** - essentially a two-question
rule set:

1. **`Stage_fear = Yes` -> Introvert.**
2. **`Stage_fear = No`** -> look at posting activity:
   - **low posting** (`Post_frequency` below ~2.5 posts) -> **Introvert**
   - **more posting** (~2.5 or above) -> **Extrovert**

That is the whole decision boundary. All preprocessing (median-impute + scale for
numerics, most-frequent-impute + one-hot for the Yes/No flags) lives inside the
serialized scikit-learn `Pipeline`, so the API consumes the **raw** data format
(Yes/No strings, floats, tolerant of nulls) and never re-implements prep.

The API also **normalizes the two Yes/No flags** (`Stage_fear`,
`Drained_after_socializing`) at the request boundary - any casing/whitespace
variant (`"yes"`, `"YES"`, `" Yes "`) is folded to the canonical `"Yes"`/`"No"`
before it reaches the pipeline. This matters because the one-hot encoder was fit
with `handle_unknown="ignore"`: an unrecognized variant would otherwise encode as
all-zeros and silently flip the prediction. Nulls are left untouched for the
imputer.

## Performance

Metrics are reported on a **held-out 20% test split** (n = 503), after dropping
exact duplicate rows to avoid train/test leakage. Positive class = Introvert.

| Metric | Value |
| --- | --- |
| Accuracy | **0.9145** |
| Precision (Introvert) | 0.8793 |
| Recall (Introvert) | 0.9315 |
| F1 (Introvert) | 0.9047 |
| ROC-AUC | 0.9242 |

Stratified 5-fold CV on the training split gives **0.9298 +/- 0.0075** accuracy for
the depth-2 tree.

As a robustness check, the shipped pipeline was scored on the full dataset in two
conditions - clean, and with ~460 cells blanked to exercise the imputer.
Predictions were identical across both, confirming the in-pipeline imputer handles
missing values without altering output. The honest generalization estimate remains
the held-out **0.9145** above.

### The ~92-93% plateau and the near-duplicate flags

This dataset plateaus around **92-93% accuracy**, and there is a clear reason.
The two Yes/No flags - `Stage_fear` and `Drained_after_socializing` - are
**perfectly redundant**: on every row where both are present they agree (phi = 1.0
in EDA). A single flag alone already reaches ~91% accuracy (a depth-1 tree), and
adding one numeric split on `Post_frequency` lifts it to ~93% - the plateau.
Heavier models (RandomForest, GradientBoosting) do **not** beat the depth-2 tree
on accuracy; they only trade interpretability for a slightly better ROC-AUC.

This is not an untuned claim. Notebook **Section 3.5** runs a `GridSearchCV` over
three families (GradientBoosting, RandomForest, DecisionTree) on the same split
and CV. The best any search finds is **0.9303 CV** (vs the depth-2 tree's 0.9298 -
a +0.0005 difference well inside the +/-0.0075 fold std), and **all** tuned winners
land on the *same* **0.9145** test accuracy. Every search also independently
re-selected a shallow model (GradientBoosting `max_depth=2`, RandomForest
`max_depth=3`, DecisionTree `max_depth=2`). The ~93% ceiling is therefore a
property of the **data** (label ambiguity + the phi = 1.0 flag redundancy), not a
shortfall of model capacity - so depth-2 stays the ship choice at zero accuracy
cost.

## Example request

```bash
curl -X POST https://scythe410-personality-classifier.hf.space/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Time_spent_Alone": 9,
    "Stage_fear": "Yes",
    "Social_event_attendance": 1,
    "Going_outside": 1,
    "Drained_after_socializing": "Yes",
    "Friends_circle_size": 2,
    "Post_frequency": 1
  }'
```

Response:

```json
{"personality": "Introvert", "probability_introvert": 0.882}
```

Nulls are accepted - any missing field is imputed inside the pipeline:

```bash
curl -X POST https://scythe410-personality-classifier.hf.space/predict \
  -H "Content-Type: application/json" \
  -d '{"Time_spent_Alone":2,"Stage_fear":null,"Social_event_attendance":7,
       "Going_outside":5,"Drained_after_socializing":"No",
       "Friends_circle_size":10,"Post_frequency":null}'
# -> {"personality":"Extrovert","probability_introvert":0.056}
```

## Project layout

```
data/         raw dataset (personality_dataset.csv)
notebooks/    ramiru-decryptogen-train-task.ipynb - EDA, model comparison, interpretation, export
models/       pipeline.joblib + metadata.json (produced by the notebook)
app/          FastAPI service (schema.py, main.py)
tests/        pytest smoke tests (TestClient)
Dockerfile    container image (python:3.12-slim, uvicorn on :7860)
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 7860
# or: docker build -t personality-api . && docker run -p 7860:7860 personality-api
```

Tests: `pytest tests/`

## Submission

- **Live deploy URL:** https://scythe410-personality-classifier.hf.space
  (Space: https://huggingface.co/spaces/scythe410/personality-classifier)
- **Training notebook:** [`notebooks/ramiru-decryptogen-train-task.ipynb`](notebooks/ramiru-decryptogen-train-task.ipynb) -
  the source of truth for training, containing EDA, stratified 5-fold model
  comparison, a hyperparameter-search due-diligence pass (Section 3.5), model
  interpretation, and the export of
  `models/pipeline.joblib` + `models/metadata.json`.

**Why a depth-2 tree over heavier models, and why probabilities are coarse.**
A depth-2 decision tree already reaches the dataset's ~93% accuracy plateau while
staying fully interpretable (a two-question rule dominated by `Stage_fear`), so
per Occam's razor there is no reason to ship a RandomForest or GradientBoosting -
they add opacity and, at best, a small ROC-AUC gain with **no** accuracy
improvement. The one trade-off is that a depth-2 tree has <= 4 leaves, so
`probability_introvert` takes only a few distinct values (coarse probabilities);
this is acceptable because the class label is the headline output, and
GradientBoosting is a drop-in upgrade on the same pipeline if smoother
probabilities are ever required.
