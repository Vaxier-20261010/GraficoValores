import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.dates import DateFormatter, date2num


OHLC_NAMES = ("open", "high", "low", "close")


def find_columns(frame: pd.DataFrame) -> tuple[str, str, str, str, str | None]:
    columns = {str(column).strip().lower(): str(column) for column in frame.columns}

    missing = [name for name in OHLC_NAMES if name not in columns]
    if missing:
        raise ValueError(
            "Faltan columnas OHLC: " + ", ".join(missing)
            + ". Las columnas disponibles son: " + ", ".join(map(str, frame.columns))
        )

    date_name = next(
        (
            columns[name]
            for name in (
                "datetime",
                "timestamp",
                "time",
                "time_utc",
                "date",
                "open_time",
            )
            if name in columns
        ),
        None,
    )
    if date_name is None:
        raise ValueError(
            "No se encontro una columna de fecha. Use datetime, timestamp, time, date u open_time."
        )

    volume_name = columns.get("volume")
    return (
        date_name,
        columns["open"],
        columns["high"],
        columns["low"],
        columns["close"],
    ) + (volume_name,)


def load_candles(
    parquet_path: Path, limit: int | None = None
) -> pd.DataFrame:
    if not parquet_path.is_file():
        raise FileNotFoundError(f"No existe el fichero: {parquet_path}")

    frame = pd.read_parquet(parquet_path)
    date_name, open_name, high_name, low_name, close_name, volume_name = find_columns(frame)

    selected = [
        date_name,
        open_name,
        high_name,
        low_name,
        close_name,
    ]
    if volume_name is not None:
        selected.append(volume_name)

    candles = frame[selected].copy()
    candles[date_name] = pd.to_datetime(candles[date_name], errors="raise")

    numeric_names = [open_name, high_name, low_name, close_name]
    if volume_name is not None:
        numeric_names.append(volume_name)
    for name in numeric_names:
        candles[name] = pd.to_numeric(candles[name], errors="raise")

    candles = candles.dropna(subset=[date_name, open_name, high_name, low_name, close_name])
    candles = candles.sort_values(date_name)

    if limit is not None:
        if limit <= 0:
            raise ValueError("El limite debe ser mayor que cero.")
        candles = candles.tail(limit)

    return candles


def plot_candles(
    candles: pd.DataFrame,
    title: str,
    output: Path | None = None,
):
    date_name, open_name, high_name, low_name, close_name, volume_name = find_columns(candles)

    positions = date2num(candles[date_name].to_numpy())
    has_volume = volume_name is not None
    if has_volume:
        figure, (price_axis, volume_axis) = plt.subplots(
            2,
            1,
            figsize=(12, 8),
            sharex=True,
            gridspec_kw={"height_ratios": (4, 1)},
        )
    else:
        figure, price_axis = plt.subplots(1, 1, figsize=(12, 7))
        volume_axis = None

    price_axis.set_title(title)
    price_axis.set_ylabel("Precio")
    price_axis.grid(True, alpha=0.25)
    price_axis.xaxis.set_major_formatter(DateFormatter("%Y-%m-%d %H:%M"))

    widths = 0.6
    for position, (_, candle) in zip(positions, candles.iterrows()):
        opening = float(candle[open_name])
        closing = float(candle[close_name])
        highest = float(candle[high_name])
        lowest = float(candle[low_name])
        color = "#26a69a" if closing >= opening else "#ef5350"

        price_axis.plot(
            [position, position],
            [lowest, highest],
            color=color,
            linewidth=1,
        )
        price_axis.plot(
            [position, position],
            [opening, closing],
            color=color,
            linewidth=max(widths * 10, 3),
            solid_capstyle="butt",
        )

    if has_volume and volume_axis is not None:
        volume_axis.bar(
            positions,
            candles[volume_name],
            width=0.6,
            color="#78909c",
            alpha=0.7,
        )
        volume_axis.set_ylabel("Volumen")
        volume_axis.grid(True, alpha=0.2)

    price_axis.autoscale_view()
    figure.autofmt_xdate()
    figure.tight_layout()

    if output is not None:
        figure.savefig(output, dpi=150)

    return figure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grafica velas OHLC desde un fichero Parquet."
    )
    parser.add_argument("parquet", type=Path, help="Ruta al fichero .parquet")
    parser.add_argument("--limit", type=int, help="Mostrar solo las ultimas N velas")
    parser.add_argument("--title", default="Grafico de velas", help="Titulo del grafico")
    parser.add_argument("--output", type=Path, help="Guardar el grafico en lugar de mostrarlo")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    candles = load_candles(args.parquet, args.limit)
    figure = plot_candles(candles, args.title, args.output)
    if args.output is not None:
        print(f"Grafico guardado en: {args.output}")
    else:
        plt.show()
        if figure is not None:
            plt.close(figure)


if __name__ == "__main__":
    main()
