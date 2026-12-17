# Odisha rice yield demonstration

A Streamlit educational prototype with a random forest trained on the 12 rows in `odisha_rice.csv`. The model supports **rice**, three dataset districts and the dataset's Kharif season. It does not model maize or wheat. Dataset provenance and representative field validation have not been established; predictions and threshold messages are not agronomic advice.

## Run locally

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Files resolve from the repository directory, so launching by an absolute path works. Use only the repository's trusted model artifacts; pickle/joblib loading executes Python code. The included artifacts were created with scikit-learn 1.7.1, which is pinned for compatibility. No personal account or password is needed. Saved results exist only in the browser's Streamlit session, not a persistent account.

To retrain deliberately (overwrites model artifacts):

```sh
python train.py
```

Importing `train` no longer trains or writes files. Tests train in a temporary directory and preserve the committed artifacts:

```sh
python -m unittest discover -s tests -v
```

The feature importance display uses the same seven columns as training and inference. No validation score is claimed from the tiny holdout. Replacing this demo with a decision-support model requires provenance, adequate geographic/season coverage, held-out evaluation and qualified domain review.

## Scope limits

The earlier password form only checked non-empty fields; it was not authentication and has been removed. There is no server account, access control or database persistence implied. Static manifest/icon files alone do not make a Streamlit deployment an offline PWA; the misleading injected manifest was removed. Deployment and real account integration are outside this checkpoint.
