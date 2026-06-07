# BrainRT Analytics

BrainRT Analytics is a Streamlit application for radiotherapy analytics, including clinical model development, established model use, voxel-based analysis, registration/alignment, batch processing, and reference/CCS setup.

## Main app file

```text
app.py
```

## Local installation

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd BrainRT_Analytics
```

### 2. Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install requirements

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

## Deployment

For Streamlit deployment, set:

```text
Main file path: app.py
```

The app requires the packages listed in:

```text
requirements.txt
```

## Important data note

Do not commit clinical imaging data, DICOM files, NIfTI files, patient-level Excel files, model exports, or runtime databases to GitHub.

The `.gitignore` file excludes common large/private clinical data formats.

## Recommended repository structure

```text
BrainRT_Analytics/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── docs/
│   ├── DEPLOYMENT.md
│   └── DATA_PRIVACY.md
├── data/
├── exports/
├── models/
├── runtime/
├── sample_data/
└── scripts/
```

## Runtime storage

GitHub stores code, not user-generated runtime files. For production use, configure persistent storage or a database for:

- Established models
- Knowledge-base records
- Validation summaries
- Registration outputs
- Batch logs

For multi-user deployment, use a private server or managed cloud storage/database rather than relying only on local Streamlit session state.
