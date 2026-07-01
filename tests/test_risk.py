from app.strategies.risk import RiskManager


def test_risk_sizing_uses_notional_not_full_equity() -> None:
    manager = RiskManager(position_notional=1000, leverage=100)

    size = manager.position_size(entry_price=50_000)
    margin = manager.margin_required()

    assert size == 0.02
    assert margin == 10


def test_entry_and_exit_fees_are_charged_on_notional() -> None:
    manager = RiskManager(position_notional=1000, leverage=100, fee_rate=0.0005)

    assert manager.entry_fee() == 0.5
    assert manager.exit_fee(exit_notional=1100) == 0.55
    assert manager.round_trip_fee(exit_notional=1100) == 1.05


def test_margin_1000_with_100x_leverage_controls_100k_notional() -> None:
    manager = RiskManager(position_notional=100_000, leverage=100, fee_rate=0.0005)

    assert manager.margin_required() == 1_000
    assert manager.position_size(entry_price=50_000) == 2
    assert manager.entry_fee() == 50
