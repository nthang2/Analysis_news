from app.domain.enums import TradeSide
from app.strategies.risk import RiskManager


def test_long_take_profit_and_stop_loss() -> None:
    manager = RiskManager(take_profit_pct=0.02, stop_loss_pct=0.005)

    assert manager.exit_signal(TradeSide.LONG, entry_price=100, high=102, low=99) == "take_profit"
    assert manager.exit_signal(TradeSide.LONG, entry_price=100, high=101, low=99.5) == "stop_loss"
    assert manager.exit_signal(TradeSide.LONG, entry_price=100, high=101, low=99.6) is None


def test_short_take_profit_and_stop_loss() -> None:
    manager = RiskManager(take_profit_pct=0.02, stop_loss_pct=0.005)

    assert manager.exit_signal(TradeSide.SHORT, entry_price=100, high=101, low=98) == "take_profit"
    assert manager.exit_signal(TradeSide.SHORT, entry_price=100, high=100.5, low=99) == "stop_loss"
    assert manager.exit_signal(TradeSide.SHORT, entry_price=100, high=100.4, low=99) is None
