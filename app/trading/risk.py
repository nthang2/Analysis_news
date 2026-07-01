from app.domain.enums import TradeSide


class RiskManager:
    def __init__(
        self,
        position_notional: float = 1_000,
        leverage: float = 100,
        take_profit_pct: float = 0.02,
        stop_loss_pct: float = 0.005,
        fee_rate: float = 0.0005,
    ) -> None:
        if position_notional <= 0:
            raise ValueError("position_notional must be positive")
        if leverage <= 0:
            raise ValueError("leverage must be positive")
        self.position_notional = position_notional
        self.leverage = leverage
        self.take_profit_pct = take_profit_pct
        self.stop_loss_pct = stop_loss_pct
        self.fee_rate = fee_rate

    def position_size(self, entry_price: float) -> float:
        if entry_price <= 0:
            raise ValueError("entry_price must be positive")
        return self.position_notional / entry_price

    def margin_required(self) -> float:
        return self.position_notional / self.leverage

    def entry_fee(self) -> float:
        return self.position_notional * self.fee_rate

    def exit_fee(self, exit_notional: float) -> float:
        return abs(exit_notional) * self.fee_rate

    def round_trip_fee(self, exit_notional: float | None = None) -> float:
        exit_value = self.position_notional if exit_notional is None else exit_notional
        return self.entry_fee() + self.exit_fee(exit_value)

    def exit_signal(
        self,
        side: TradeSide,
        entry_price: float,
        high: float,
        low: float,
    ) -> str | None:
        if side == TradeSide.LONG:
            if high >= entry_price * (1 + self.take_profit_pct):
                return "take_profit"
            if low <= entry_price * (1 - self.stop_loss_pct):
                return "stop_loss"
            return None
        if low <= entry_price * (1 - self.take_profit_pct):
            return "take_profit"
        if high >= entry_price * (1 + self.stop_loss_pct):
            return "stop_loss"
        return None
