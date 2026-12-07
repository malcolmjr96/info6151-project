# Gold Price Analytics Dashboard

INFO-6151 capstone project exploring historical XAU/USD daily prices from 2004–2024 using Python, exploratory data analysis, machine learning and Streamlit.

## Features

- Historical closing prices with 50- and 200-observation moving averages
- Annual returns with best and worst years highlighted
- Rolling 30-observation volatility and market event annotations
- Monthly seasonality bar chart showing average historical returns by calendar month
- Interactive six-month candlestick and volume chart
- Actual versus predicted closing prices, RMSE and MAPE
- Price direction classification and baseline accuracy
- Highest historical closing price, its date and total growth

## Technology stack

Python, Pandas, NumPy, Plotly, Streamlit, scikit-learn, Matplotlib, Seaborn and Jupyter.

## Machine learning

The dashboard implements Linear Regression and Random Forest Regression for next-observation closing price prediction, and Logistic Regression for next-observation direction classification. It uses a chronological 80/20 split after feature preparation and compares regression with a current-close baseline and classification with a training-majority baseline. Predictions use observed historical inputs, not recursive forecasts or live prices.

## Dataset

Source: [Novandra Anugrah — XAU/USD Gold Price Historical Data](https://www.kaggle.com/datasets/novandraanugrah/xauusd-gold-price-historical-data-2004-2024).

Place the daily CSV, named `gold_daily.csv`, next to `app.py`. It is a semicolon-delimited file containing Date, Open, High, Low, Close and Volume. The dashboard filters observations to 2004–2024, sorts dates, removes duplicates and invalid OHLC/volume records, and computes returns and indicators. Use the original project snapshot to reproduce results; the source may be updated. Check the dataset's applicable redistribution terms before publishing a copy.

## Setup and installation

### Prerequisites

- Python 3.11 or 3.12 (recommended; available at [python.org](https://www.python.org/downloads/))
- Git ([installation instructions](https://git-scm.com/downloads))
- A terminal and web browser

### 1. Clone the repository

Copy the repository HTTPS URL from GitHub's **Code** menu. Replace the placeholder below with that URL before running the command:

```bash
git clone <REPOSITORY_URL>
cd info6151-project
```

If you already have the project folder locally, skip cloning and open a terminal in that folder. If the cloned folder has a different name, use that name instead.

### 2. Create and activate a virtual environment

**macOS / Linux**

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
py --version
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

The terminal prompt should show `(.venv)` after activation.

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `requirements.txt` is missing, install the dashboard and notebook dependencies directly:

```bash
python -m pip install streamlit pandas numpy plotly scikit-learn matplotlib seaborn statsmodels notebook
```

### 4. Prepare the dataset

If `gold_daily.csv` is not included in the repository, download the daily XAU/USD CSV from the [Kaggle dataset](https://www.kaggle.com/datasets/novandraanugrah/xauusd-gold-price-historical-data-2004-2024/data). Extract it if necessary, rename the daily file to `gold_daily.csv` and place it in the same directory as `app.py`.

The application expects semicolon-separated columns: `Date;Open;High;Low;Close;Volume`, with dates formatted as `YYYY.MM.DD HH:MM`. Use the daily timeframe, not minute, weekly or monthly files.

### 5. Launch the dashboard

```bash
python -m streamlit run app.py
```

The dashboard opens in a separate browser window or tab. If it does not open automatically, visit [http://localhost:8501](http://localhost:8501).

Explore the interactive charts, select a forecasting model and compare its evaluation metrics with the baseline. Initial model calculations may take a moment; results are cached by Streamlit.

To stop the dashboard, press **Ctrl+C** in the terminal. To leave the virtual environment, run `deactivate`.

### 6. Run the Jupyter Notebook (optional)

With the virtual environment activated:

```bash
python -m pip install notebook matplotlib seaborn
python -m jupyter notebook Gold_Price_Analysis.ipynb
```

Open the notebook and run the cells in order. The dashboard runs independently; opening the notebook is not required to launch Streamlit.

### Launch again later

From the project folder on macOS/Linux:

```bash
source .venv/bin/activate
python -m streamlit run app.py
```

On Windows, use the activation command from Step 2 instead.

## Troubleshooting

| Issue | Solution |
| --- | --- |
| `python3: command not found` | Install Python and reopen the terminal. On Windows use `py`. |
| `No module named streamlit` or another missing module | Activate `.venv` and reinstall dependencies with `python -m pip install -r requirements.txt`. |
| `gold_daily.csv` not found | Ensure the daily CSV has the exact filename and is next to `app.py`. |
| CSV parsing error | Check that the daily file uses semicolons and the expected date format. |
| Port 8501 already in use | Stop the existing app or run `python -m streamlit run app.py --server.port 8502`. |
| Browser does not open | Visit the local URL printed in the terminal. |

## Repository structure

```text
app.py                       # Standalone dashboard
Gold_Price_Analysis.ipynb    # Exploratory analysis notebook
gold_daily.csv               # Local historical dataset
README.md                    # Project documentation and setup
requirements.txt             # Python dependencies
.streamlit/config.toml       # Optional dashboard theme
.gitignore                   # Local files excluded from version control
```

## Limitations

Historical analysis only; the highest closing price refers to the dataset period. Model performance should be interpreted relative to the baselines. The dashboard is for educational purposes and is not investment advice.
