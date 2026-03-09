from typing import List, Optional, Tuple
from torch import Tensor
import torch
from alphagen.data.calculator import AlphaCalculator
from alphagen.data.expression import Expression
from alphagen.utils.correlation import batch_pearsonr, batch_spearmanr
from alphagen.utils.pytorch_utils import normalize_by_day
from alphagen_qlib.weather_data import WeatherData


class WeatherDataCalculator(AlphaCalculator):
    def __init__(self, data: WeatherData, data_target:WeatherData, target: Optional[Expression]):
        self.data = data
        self.target = data_target
        print("data.shape: ", self.data.data.shape)
        print("data.device:", self.data.device)
        if target is None: # Combination-only mode
            self.target_value = None
        else:
            self.target_value = normalize_by_day(target.evaluate(self.target))
            print("target_data.shape: ", self.target_value.data.shape)
            print("target_value.device:", self.target_value.device)

    def _calc_alpha(self, expr: Expression) -> Tensor:
        # return expr.evaluate(self.data)
        return normalize_by_day(expr.evaluate(self.data))

    # def _calc_IC(self, value1: Tensor, value2: Tensor) -> float:
    #     return batch_pearsonr(value1, value2).mean().item()

    def _calc_IC(self, value1: Tensor, value2: Tensor) -> Tensor:
        return batch_pearsonr(value1, value2).mean()
    
    # def _calc_rIC(self, value1: Tensor, value2: Tensor) -> float:
    #     return batch_spearmanr(value1, value2).mean().item()

    def _calc_rIC(self, value1: Tensor, value2: Tensor) -> Tensor:
        return batch_spearmanr(value1, value2).mean()

    # def calc_single_IC_ret(self, expr: Expression) -> float:
    #     value = self._calc_alpha(expr)
    #     return self._calc_IC(value, self.target_value)
    
    def calc_single_IC_ret(self, expr: Expression) -> Tensor:
        value = self._calc_alpha(expr)
        return self._calc_IC(value, self.target_value)

    # def calc_single_rIC_ret(self, expr: Expression) -> float:
    #     value = self._calc_alpha(expr)
    #     return self._calc_rIC(value, self.target_value)

    def calc_single_rIC_ret(self, expr: Expression) -> Tensor:
        value = self._calc_alpha(expr)
        return self._calc_rIC(value, self.target_value)

    def calc_single_all_ret(self, expr: Expression) -> Tuple[float, float]:
        value = self._calc_alpha(expr)
        return self._calc_IC(value, self.target_value), self._calc_rIC(value, self.target_value)

    def calc_single_all_ret(self, expr: Expression) -> Tuple[Tensor, Tensor]:
        value = self._calc_alpha(expr)
        return self._calc_IC(value, self.target_value), self._calc_rIC(value, self.target_value)


    # def calc_mutual_IC(self, expr1: Tensor, expr2: Tensor) -> float: 
    #     value1, value2 = self._calc_alpha(expr1), self._calc_alpha(expr2)
    #     return self._calc_IC(value1, value2)

    def calc_mutual_IC(self, expr1: Tensor, expr2: Tensor) -> Tensor: 
        value1, value2 = self._calc_alpha(expr1), self._calc_alpha(expr2)
        return self._calc_IC(value1, value2)
    
    # def calc_mutual_IC_(self, expr1: Expression, expr2: Expression) -> float:
    #     value1, value2 = self._calc_alpha(expr1), self._calc_alpha(expr2)
    #     return self._calc_IC(value1, value2)

    def calc_mutual_IC_(self, expr1: Expression, expr2: Expression) -> Tensor:
        value1, value2 = self._calc_alpha(expr1), self._calc_alpha(expr2)
        return self._calc_IC(value1, value2)

    def make_ensemble_alpha(self, exprs: List[Expression], weights: List[float]) -> Tensor:
        n = len(exprs)
        factors: List[Tensor] = [self._calc_alpha(exprs[i]) * weights[i] for i in range(n)]
        return sum(factors)  # type: ignore
   
    # def calc_pool_IC_ret(self, exprs: List[Expression], weights: List[float]) -> float:
    #     with torch.no_grad():
    #         ensemble_value = self.make_ensemble_alpha(exprs, weights)
    #         return self._calc_IC(ensemble_value, self.target_value)

    def calc_pool_IC_ret(self, exprs: List[Expression], weights: List[float]) -> Tensor:
        with torch.no_grad():
            ensemble_value = self.make_ensemble_alpha(exprs, weights)
            return self._calc_IC(ensemble_value, self.target_value)

    # def calc_pool_rIC_ret(self, exprs: List[Expression], weights: List[float]) -> float:
    #     with torch.no_grad():
    #         ensemble_value = self.make_ensemble_alpha(exprs, weights)
    #         return self._calc_rIC(ensemble_value, self.target_value)

    def calc_pool_rIC_ret(self, exprs: List[Expression], weights: List[float]) -> Tensor:
        with torch.no_grad():
            ensemble_value = self.make_ensemble_alpha(exprs, weights)
            return self._calc_rIC(ensemble_value, self.target_value)

    # def calc_pool_all_ret(self, exprs: List[Expression], weights: List[float]) -> Tuple[float, float]:
    #     with torch.no_grad():
    #         ensemble_value = self.make_ensemble_alpha(exprs, weights)
    #     return self._calc_IC(ensemble_value, self.target_value), self._calc_rIC(ensemble_value, self.target_value)
    
    def calc_pool_all_ret(self, exprs: List[Expression], weights: List[float]) -> Tuple[Tensor, Tensor]:
        with torch.no_grad():
            ensemble_value = self.make_ensemble_alpha(exprs, weights)
        return self._calc_IC(ensemble_value, self.target_value), self._calc_rIC(ensemble_value, self.target_value)

                