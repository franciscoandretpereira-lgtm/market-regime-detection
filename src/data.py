import yfinance as yf
import pandas as pd


class MarketData:

    def __init__(self, ticker, start_date):
        self.ticker = ticker
        self.start_date = start_date
        self.data = None

    def download(self):

        raw_data = yf.download(
            self.ticker,
            start=self.start_date,
            auto_adjust=True,
            progress=False
        )

        if raw_data.empty:
            raise ValueError("No market data was downloaded.")

        if isinstance(raw_data.columns, pd.MultiIndex):
            raw_data.columns = raw_data.columns.get_level_values(0)

        self.data = raw_data[['Close']].copy()
        self.data.columns = ['Price']

        return self.data