# Adding or correcting data

1. Put the table exactly as published in `data/raw/` (one row per line, cells separated by `|`, no edits) and register it in `data/curated/sources.psv`.
2. Record the SHA-256 of that text in `data/curated/source_hashes.json`.
3. Write a loader in `scripts/build_database.py` that maps the table to the common columns. Never overwrite a published number: use the `*_reported` columns, and leave the harmonised column empty when the meaning of a value is not established.
4. Add a flag from `data/curated/flags.psv` for every assumption. New flags need a definition there.
5. Run `python scripts/run_all.py`. All checks must pass.

Errors in a source are corrected only in the harmonised columns or with a flag, with the evidence in `notes`. If you have the original paper of a flagged record, open an issue with its `record_id` and the page or table that settles the question.
