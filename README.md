# HW4: Who Should Be in the Room

| File | What it is |
|---|---|
| `make_vectors.py` | Rebuilds `stocks.csv` and `managers.csv` offline from the supplied `data/` files and `external.parquet` (numpy/pandas only, fixed seed). |
| `external.parquet` | The only outside data: SEC SIC industry code per stock (from EDGAR). |
| `stocks.csv`, `managers.csv` | The submitted 16-dimensional vectors. |
| `backtest.py` | Time-respecting backtests used to choose the design. |
| `fetch_sic.py` | How the SIC codes in `external.parquet` were collected from EDGAR (online, run once). |
| `design.md`, `answers.md` | Write-ups. |

Reproduce (the supplied `data/` folder is not committed):

```
pip install numpy pandas pyarrow
python make_vectors.py path/to/data      # default: ./data
python check_tables.py stocks.csv managers.csv
```
