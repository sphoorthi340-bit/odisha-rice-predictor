# Odisha rice yield demonstration

[Launch the rice inference lab](https://odisha-rice-predictor-i3mgr7kaaayr3nnzuspzks.streamlit.app/) · [Engineering case study](https://sphoorthi340-bit.github.io/Tech-Portfolio-Website/projects/rice/) · [All eight demos](https://sphoorthi340-bit.github.io/Tech-Portfolio-Website/#projects)

Free hosting may sleep. Open deliberately and allow time to wake; the captured model result below and the case study are available immediately.


A Streamlit educational prototype with a random forest trained on the 12 rows in `odisha_rice.csv`. The model supports **rice**, three dataset districts and the dataset's Kharif season. It does not model maize or wheat. Dataset provenance and representative field validation have not been established; predictions and threshold messages are not agronomic advice.

![Real model result at desktop width](assets/rice-1440.png)

**Try it:** predict the first CSV row, change rainfall and predict again. The last two results are compared within your session. Reset clears results and saved entries. Nitrogen units are unverified in the source CSV.

[Launch the inference lab](https://odisha-rice-predictor-i3mgr7kaaayr3nnzuspzks.streamlit.app/) · [How it works](#how-it-works)

## How it works

```mermaid
flowchart LR
  CSV[12 example rows] --> Train[Explicit train.py]
  Train --> Artifacts[Saved encoders and random forest]
  Inputs[Validated seven-feature input] --> Encode[Saved category encoding]
  Encode --> Inference[Saved model inference]
  Artifacts --> Inference
  Inference --> Session[Yield and session comparison]
```

| Component | Technology / job | Decision and source |
|---|---|---|
| UI | Streamlit and Altair | Session state keeps comparisons isolated; `app.py` |
| Contract | pandas validation | Fixed feature ordering and fitted categories; `inference.py` |
| Model | scikit-learn random forest | Reuse trusted artifacts; training never occurs at startup; `train.py` |

The seven importances describe the fitted model globally and do not explain causality for a farm. The model uses nine training rows from the twelve-row example; no field accuracy is claimed.

## Deployment and verification

The public application is hosted on [Streamlit Community Cloud](https://odisha-rice-predictor-i3mgr7kaaayr3nnzuspzks.streamlit.app/). The provider tracks main/app.py, and the technical panel exposes its checked-out source revision. Deploy `app.py` with Python 3.12 and the pinned `requirements.txt`, from the reviewed branch revision. No secrets are required. The service may sleep; retain this screenshot and retry after waking it. Community Cloud account inventory and the running inference lab were verified on 2026-12-20; use the free public Community Cloud app without paid services. Roll back by selecting the previous known-good commit in the host and reverting only this PR if required.

Verification: five unittest cases pass locally, including two fixed rows against the saved model, invalid inputs, session comparison, independent sessions, save and reset. Desktop (1440) and emulated phone (390) screenshots capture real inference. No physical phone was available.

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

The earlier password form only checked non-empty fields; it was not authentication and has been removed. There is no server account, access control or database persistence implied. Static manifest/icon files alone do not make a Streamlit deployment an offline PWA; the misleading injected manifest was removed. The demo deliberately does not introduce real accounts or persistence.
