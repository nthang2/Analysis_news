import backtrader as bt

from app.domain.enums import TradeSide
from app.trading.engine import TradeState, TradingEngine
from app.trading.risk import RiskManager


class NewsEventStrategy(bt.Strategy):
    params = (
        ("impact_threshold", 0.7),
        ("position_notional", 1_000.0),
        ("leverage", 100.0),
        ("take_profit_pct", 0.02),
        ("stop_loss_pct", 0.005),
        ("fee_rate", 0.0005),
    )

    def __init__(self) -> None:
        self.risk = RiskManager(
            position_notional=self.p.position_notional,
            leverage=self.p.leverage,
            take_profit_pct=self.p.take_profit_pct,
            stop_loss_pct=self.p.stop_loss_pct,
            fee_rate=self.p.fee_rate,
        )
        self.engine = TradingEngine(risk=self.risk, impact_threshold=self.p.impact_threshold)
        self.pending_order = None
        self.current_trade: TradeState | None = None
        self.trade_records: list[dict] = []

    def next(self) -> None:
        if self.pending_order:
            return

        current_high = float(self.data.high[0])
        current_low = float(self.data.low[0])

        if self.position:
            if self.current_trade is None:
                return
            decision = self.engine.exit_decision(
                trade=self.current_trade,
                high=current_high,
                low=current_low,
            )
            if decision.should_exit:
                order = self.close()
                order.addinfo(action="exit", reason=decision.reason)
                self.pending_order = order
            return

        impact = float(self.data.impact_score[0])
        direction = int(self.data.direction_num[0])
        entry_price = float(self.data.close[0])
        decision = self.engine.entry_decision(
            impact_score=impact,
            direction_num=direction,
            close=entry_price,
            available_cash=self.broker.getcash(),
        )
        if not decision.should_enter or decision.side is None:
            return

        if decision.side == TradeSide.LONG:
            order = self.buy(size=decision.size)
            order.addinfo(action="entry", side=TradeSide.LONG.value)
        else:
            order = self.sell(size=decision.size)
            order.addinfo(action="entry", side=TradeSide.SHORT.value)
        self.pending_order = order

    def notify_order(self, order) -> None:
        if order.status in [order.Submitted, order.Accepted]:
            return

        if order.status == order.Completed:
            action = order.info.get("action")
            executed_price = float(order.executed.price)
            executed_size = abs(float(order.executed.size))
            executed_dt = self.data.datetime.datetime(0).isoformat()

            if action == "entry":
                side = TradeSide(order.info.get("side"))
                self.current_trade = self.engine.entry_state(
                    side=side,
                    entry_datetime=executed_dt,
                    entry_price=executed_price,
                    size=executed_size,
                )
                self.broker.add_cash(-self.current_trade.entry_fee)
            elif action == "exit" and self.current_trade is not None:
                record = self.engine.exit_record(
                    trade=self.current_trade,
                    exit_datetime=executed_dt,
                    exit_price=executed_price,
                    exit_reason=order.info.get("reason", "close"),
                )
                self.broker.add_cash(-record["exit_fee"])
                self.trade_records.append(record)
                self.current_trade = None

        if order.status in [order.Completed, order.Canceled, order.Margin, order.Rejected]:
            self.pending_order = None
