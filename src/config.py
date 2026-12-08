"""台灣期交所 (TAIFEX) 臺指期貨合約規格與交易成本設定.

預設以「小型臺指期貨 (MTX)」為主，亦支援一鍵切換：
- MTX（小台指）：每點 NT$50
- TX （大台指）：每點 NT$200
- TMF（微台指）：每點 NT$10
"""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class FuturesConfig:
    """期貨合約與回測交易成本參數."""

    symbol: str = "MTX"
    finmind_data_id: str = "MTX"
    name: str = "小型臺指期貨 (小台 MTX)"
    point_value: int = 50               # 每點價值（新台幣）：小台 50 元 / 點
    initial_margin: int = 175_250       # 期交所最新公告原始保證金參考值（小台 175,250 元）
    maintenance_margin: int = 134_500   # 期交所最新公告維持保證金參考值（小台 134,500 元）
    fee_per_side: float = 20.0          # 單邊每口期貨商手續費（新台幣）
    tax_rate: float = 0.00002           # 期貨交易稅率：十萬分之二 (0.002%)
    slippage_points: float = 1.0        # 單邊預估滑價點數（1 點 = 50 元）
    charge_rollover_cost: bool = True   # 留倉跨月結算轉倉時，是否扣除一買一賣轉倉成本

    def calc_side_cost_ntd(self, raw_price: float, contracts: int = 1) -> float:
        """計算單邊進場或出場的總交易摩擦成本（手續費 + 期交稅 + 滑價，單位：NT$）."""
        if contracts <= 0:
            return 0.0
        notional = raw_price * self.point_value
        tax_per_contract = round(notional * self.tax_rate)
        slippage_ntd = self.slippage_points * self.point_value
        return float((self.fee_per_side + tax_per_contract + slippage_ntd) * contracts)


CONTRACT_SPECS: Dict[str, FuturesConfig] = {
    "MTX": FuturesConfig(
        symbol="MTX",
        finmind_data_id="MTX",
        name="小型臺指期貨 (小台 MTX)",
        point_value=50,
        initial_margin=175_250,
        maintenance_margin=134_500,
        fee_per_side=20.0,
        tax_rate=0.00002,
        slippage_points=1.0,
    ),
    "TX": FuturesConfig(
        symbol="TX",
        finmind_data_id="TX",
        name="臺股期貨 (大台 TX)",
        point_value=200,
        initial_margin=701_000,
        maintenance_margin=538_000,
        fee_per_side=45.0,
        tax_rate=0.00002,
        slippage_points=1.0,
    ),
    "TMF": FuturesConfig(
        symbol="TMF",
        finmind_data_id="MTX",  # 歷史長週期點位以 MTX/TX 連續序列為準，合約乘數改用 10 元/點
        name="微型臺指期貨 (微台 TMF)",
        point_value=10,
        initial_margin=35_050,
        maintenance_margin=26_900,
        fee_per_side=10.0,
        tax_rate=0.00002,
        slippage_points=1.0,
    ),
}


def get_contract_config(symbol: str = "MTX", **overrides) -> FuturesConfig:
    """取得指定台指期商品規格，並允許覆寫手續費、滑價或保證金參數."""
    key = symbol.upper()
    if key not in CONTRACT_SPECS:
        raise ValueError(f"不支援的合約代碼: {symbol}，可用選項: {list(CONTRACT_SPECS.keys())}")
    base = CONTRACT_SPECS[key]
    if not overrides:
        return base
    params = {**base.__dict__, **overrides}
    return FuturesConfig(**params)
