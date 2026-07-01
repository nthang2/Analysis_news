import backtrader as bt


class NewsFeaturePandasData(bt.feeds.PandasData):
    lines = ("sentiment_score", "impact_score", "confidence", "direction_num")
    params = (
        ("sentiment_score", -1),
        ("impact_score", -1),
        ("confidence", -1),
        ("direction_num", -1),
    )
