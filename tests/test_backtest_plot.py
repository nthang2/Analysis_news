from pathlib import Path

from app.backtest.engine import BacktestEngine
from app.config import Settings


class FakeFigure:
    def __init__(self) -> None:
        self.saved_path: Path | None = None
        self.dpi: int | None = None
        self.bbox_inches: str | None = None

    def savefig(self, output_path: Path, dpi: int, bbox_inches: str) -> None:
        self.saved_path = output_path
        self.dpi = dpi
        self.bbox_inches = bbox_inches
        output_path.write_text("saved")


class FakeCerebro:
    def __init__(self, figure: FakeFigure) -> None:
        self.figure = figure
        self.show_values: list[bool] = []

    def plot(self, style: str, show: bool) -> list[list[FakeFigure]]:
        assert style == "candlestick"
        self.show_values.append(show)
        return [[self.figure]]


def test_save_plot_saves_same_backtrader_figure_without_subprocess(
    tmp_path: Path,
    monkeypatch,
) -> None:
    figure = FakeFigure()
    cerebro = FakeCerebro(figure)
    closed = []
    monkeypatch.setattr(
        "app.backtest.engine.plt.close",
        lambda fig: closed.append(fig),
    )
    output_path = tmp_path / "plot.png"

    BacktestEngine(Settings())._save_plot(
        cerebro=cerebro,
        output_path=output_path,
        show_plot=True,
    )

    assert cerebro.show_values == [True]
    assert figure.saved_path == output_path
    assert figure.dpi == 140
    assert figure.bbox_inches == "tight"
    assert closed == [figure]
    assert output_path.read_text() == "saved"
