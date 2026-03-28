# drift

Catch meaning changes that a plain text diff misses.
This MVP scores semantic drift between matching sections using embeddings and cosine similarity.
Run: `python -m pip install -e .` then `python -m drift before.txt after.txt`
