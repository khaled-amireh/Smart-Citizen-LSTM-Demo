# Smart Citizen LSTM Demo

An AI-powered municipal complaint classification demo using an LSTM deep learning model.

**Live demo:** [Open Smart Citizen](https://smart-citizen-lstm-demo.streamlit.app/)

**Source:** [GitHub repository](https://github.com/khaled-amireh/Smart-Citizen-LSTM-Demo)

Smart Citizen accepts a written English complaint and suggests one of five municipal categories. The Streamlit app runs inference with the saved Keras model and displays its confidence and complete probability distribution. It does not submit a complaint to a municipality.

## Features

- LSTM inference in a single Streamlit application.
- Five category probabilities and the highest-probability category.
- Input validation and clear control.
- Responsive dashboard layout.
- Model loading cached with `st.cache_resource`.
- Saved vocabulary and preprocessing are preserved in the trained model and shared cleaning function.

## Technologies

- Python 3.11
- Streamlit 1.41.1
- TensorFlow 2.16.1 / Keras 3.16.0
- NumPy 1.26.4

## Model

The model uses the original notebook architecture:

```text
TextVectorization → Embedding(64) → LSTM(64) → Dropout(0.3) → Dense(5, softmax)
```

It was compiled with Adam at learning rate 0.001 and sparse categorical crossentropy. The `TextVectorization` vocabulary was learned from training data only and is embedded in `models/complaint_lstm.keras`. Category ordering is stored in `models/class_names.json`:

1. Drainage Blockage
2. Garbage
3. Road Damage
4. Streetlight Fault
5. Water Leakage

The web app loads the saved model; it does not train or change the model at startup.

## Dataset

The original project dataset has 5,195 English complaint records in five categories, with `group_id` values used to keep related templates in the same split. The training pipeline cleaned the text, removed short rows and normalized duplicates, and produced 5,179 records. The CSV is intentionally not included in this public deployment repository because no dataset license or publication permission was present in the project files. The app does not need the CSV for inference.

## Evaluation

Measured values from `models/training_metadata.json`:

| Metric | Result |
| --- | ---: |
| Test records | 813 |
| Test accuracy | 98.89% |
| Test macro F1 | 98.88% |
| Epochs completed | 9 |

The split used seed 42: 3,573 training, 793 validation, and 813 test records. These results describe this dataset split and do not establish performance on real-world municipal complaints.

## Install and run locally

Use Python 3.11. From the repository root:

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

**macOS or Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and choose **Create app**.
2. Select this GitHub repository and its `main` branch.
3. Set the entrypoint to `app.py`.
4. In **Advanced settings**, select Python 3.11.
5. Deploy. Cloud installs packages from `requirements.txt` and reads model files at their relative paths under `models/`.

The model is about 0.9 MB, so Git LFS is not needed. The model artifact must stay in the Git repository for the app to load it.

## Limitations

- English text only; one category is predicted per complaint.
- The dataset includes template-like examples, so performance may differ on locally collected complaints.
- A prediction is a suggestion and requires human review.
- The demo does not predict urgency and does not send or resolve complaints.
- The training dataset is not redistributed because its publication terms could not be verified.
