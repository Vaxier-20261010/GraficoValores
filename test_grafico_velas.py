import tempfile
import unittest
from pathlib import Path

import pandas as pd

from grafico_velas import load_candles, plot_candles


class CandleChartTests(unittest.TestCase):
    def test_load_and_plot_parquet(self):
        frame = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(
                    ["2026-01-01 09:00", "2026-01-01 09:01"]
                ),
                "open": [10.0, 11.0],
                "high": [12.0, 13.0],
                "low": [9.0, 10.0],
                "close": [11.0, 10.5],
                "volume": [100.0, 120.0],
            }
        )

        with tempfile.TemporaryDirectory() as directory:
            parquet_path = Path(directory) / "candles.parquet"
            frame.to_parquet(parquet_path)

            candles = load_candles(parquet_path)
            figure = plot_candles(candles, "Prueba")
            self.assertEqual(len(candles), 2)
            self.assertEqual(len(figure.axes), 2)

    def test_missing_ohlc_column_has_clear_error(self):
        frame = pd.DataFrame({"timestamp": ["2026-01-01"], "open": [1.0]})

        with tempfile.TemporaryDirectory() as directory:
            parquet_path = Path(directory) / "invalid.parquet"
            frame.to_parquet(parquet_path)

            with self.assertRaisesRegex(ValueError, "Faltan columnas OHLC"):
                load_candles(parquet_path)

    def test_plot_without_volume(self):
        frame = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(["2026-01-01"]),
                "open": [10.0],
                "high": [12.0],
                "low": [9.0],
                "close": [11.0],
            }
        )

        with tempfile.TemporaryDirectory() as directory:
            parquet_path = Path(directory) / "candles.parquet"
            frame.to_parquet(parquet_path)

            candles = load_candles(parquet_path)
            figure = plot_candles(candles, "Sin volumen")
            self.assertEqual(len(figure.axes), 1)

    def test_load_time_utc_column(self):
        frame = pd.DataFrame(
            {
                "time_utc": pd.to_datetime(
                    ["2026-01-01 09:00"], utc=True
                ),
                "open": [10.0],
                "high": [12.0],
                "low": [9.0],
                "close": [11.0],
            }
        )

        with tempfile.TemporaryDirectory() as directory:
            parquet_path = Path(directory) / "candles.parquet"
            frame.to_parquet(parquet_path)

            candles = load_candles(parquet_path)
            self.assertEqual(len(candles), 1)


if __name__ == "__main__":
    unittest.main()
