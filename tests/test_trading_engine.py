from app.domain.enums import TradeSide
from app.trading.engine import TradeState, TradingEngine
from app.trading.risk import RiskManager


def test_entry_decision_uses_action_direction_and_fixed_notional() -> None:
    engine = TradingEngine(
        risk=RiskManager(position_notional=100_000, leverage=100, fee_rate=0.0005),
        impact_threshold=0.7,
    )

    decision = engine.entry_decision(
        impact_score=0.9,
        direction_num=1,
        close=50_000,
        available_cash=10_000,
    )

    assert decision.should_enter is True
    assert decision.side == TradeSide.LONG
    assert decision.size == 2
    assert decision.margin_required == 1_000
    assert decision.entry_fee == 50


def test_entry_decision_rejects_low_impact_neutral_and_insufficient_cash() -> None:
    engine = TradingEngine(
        risk=RiskManager(position_notional=100_000, leverage=100, fee_rate=0.0005),
        impact_threshold=0.7,
    )

    assert (
        engine.entry_decision(
            impact_score=0.69,
            direction_num=1,
            close=50_000,
            available_cash=10_000,
        ).reason
        == "impact_below_threshold"
    )
    assert (
        engine.entry_decision(
            impact_score=0.9,
            direction_num=0,
            close=50_000,
            available_cash=10_000,
        ).reason
        == "neutral_signal"
    )
    assert (
        engine.entry_decision(
            impact_score=0.9,
            direction_num=-1,
            close=50_000,
            available_cash=1_000,
        ).reason
        == "insufficient_cash"
    )


def test_exit_decision_uses_tp_sl_without_backtrader() -> None:
    engine = TradingEngine(
        risk=RiskManager(take_profit_pct=0.02, stop_loss_pct=0.005),
        impact_threshold=0.7,
    )
    trade = TradeState(
        side=TradeSide.SHORT,
        entry_datetime="2022-01-01T00:00:00",
        entry_price=100,
        size=1,
        entry_fee=0.05,
        margin_required=10,
        notional=100,
    )

    decision = engine.exit_decision(trade=trade, high=100.4, low=98)

    assert decision.should_exit is True
    assert decision.reason == "take_profit"


def test_exit_record_calculates_short_pnl_and_fees() -> None:
    engine = TradingEngine(
        risk=RiskManager(position_notional=100_000, leverage=100, fee_rate=0.0005),
        impact_threshold=0.7,
    )
    trade = TradeState(
        side=TradeSide.SHORT,
        entry_datetime="2022-01-01T00:00:00",
        entry_price=50_000,
        size=2,
        entry_fee=50,
        margin_required=1_000,
        notional=100_000,
    )

    record = engine.exit_record(
        trade=trade,
        exit_datetime="2022-01-01T00:30:00",
        exit_price=49_000,
        exit_reason="take_profit",
    )

    assert record["side"] == "short"
    assert record["gross_pnl"] == 2_000
    assert record["exit_fee"] == 49
    assert record["net_pnl"] == 1_901
