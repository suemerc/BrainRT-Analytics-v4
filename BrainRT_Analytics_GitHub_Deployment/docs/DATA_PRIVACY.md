# Data Privacy and GitHub Use

## Do not commit

Do not commit:

- Patient-level Excel files
- DICOM files
- NIfTI files
- RTSTRUCT/RTDOSE data
- Registration outputs
- Model files containing patient-derived data
- SQLite/runtime databases
- API keys or passwords

## Safe to commit

Usually safe:

- Source code
- Documentation
- Empty folder placeholders
- Synthetic sample datasets
- Configuration templates

## Private repository

Use a private GitHub repository for development.

## Clinical deployment

For clinical or institutional research deployment, use:

- Secure server
- Access control
- Persistent storage
- Backups
- Audit trail
- Data governance review
