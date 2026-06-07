# Deployment Guide

## Option 1: Streamlit Community Cloud

This is the simplest deployment route for a prototype.

1. Create a GitHub repository.
2. Upload the repository files.
3. Go to Streamlit Community Cloud.
4. Create a new app.
5. Select the GitHub repository.
6. Set the main file path to:

```text
app.py
```

7. Deploy.

## Option 2: Local workstation deployment

Use this for testing with local imaging folders.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Option 3: Institutional server deployment

Recommended for real clinical/research use.

Suggested setup:

```text
Private GitHub repository
↓
Institutional server
↓
Persistent storage folder
↓
Streamlit service
↓
Regular backup
```

## Persistent storage

The app should not rely on GitHub for generated files. GitHub is for source code only.

For production, configure persistent locations for:

```text
registered image outputs
batch processing logs
model exports
knowledge-base records
validation summaries
```

## Large file handling

Do not upload clinical DICOM/NIfTI data to GitHub.

Use:

```text
local secure folder
institutional network storage
cloud bucket with access controls
database/object storage
```

## Suggested Streamlit config

The included file:

```text
.streamlit/config.toml
```

sets higher upload and message limits. Large imaging workflows may still require local/server deployment rather than browser upload.
