# HW4: Who Should Be in the Room

| File | What it is |
|---|---|
| `make_vectors.py` | Rebuilds `stocks.csv` and `managers.csv` offline from the supplied `data/` files and `external.parquet` (numpy/pandas only, fixed seed). |
| `external.parquet` | The only outside data, from SEC EDGAR: each stock's SIC industry code, and a 768-number text embedding of its filing (prospectus summary for IPOs, Item 1 Business for established stocks; bge-base-en-v1.5 at the pinned revision) with the form, date and accession of that filing. |
| `stocks.csv`, `managers.csv` | The submitted 16-dimensional vectors. |
| `backtest.py` | Time-respecting backtests used to choose the design (`--text` compares filing-text weights). |
| `fetch_sic.py` | How the SIC codes in `external.parquet` were collected from EDGAR (online, run once). |
| `fetch_text.py` | How the text embeddings in `external.parquet` were built from EDGAR filings (online, run once; needs sentence-transformers and torch). |
| `design.md`, `answers.md` | Write-ups. |

Reproduce (the supplied `data/` folder is not committed; text embeddings are read from `external.parquet`, so no model or internet is needed):

```
pip install numpy pandas pyarrow
python make_vectors.py path/to/data      # default: ./data
python check_tables.py stocks.csv managers.csv
```
