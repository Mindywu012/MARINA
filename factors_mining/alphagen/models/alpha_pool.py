from itertools import count
import math
from typing import List, Optional, Tuple, Set
from abc import ABCMeta, abstractmethod
import time
import numpy as np
import torch
from torch import Tensor
from alphagen.data.calculator import AlphaCalculator

from alphagen.data.expression import Expression
from alphagen.utils.correlation import batch_pearsonr, batch_spearmanr
from alphagen.utils.pytorch_utils import masked_mean_std
from alphagen_qlib.weather_data import WeatherData
from alphagen_generic.convert_rl_to_gp import transform_expressions
from alphagen_qlib.calculator import WeatherDataCalculator

Current_rl_to_gp = []

class AlphaPoolBase(metaclass=ABCMeta):
    def __init__(
        self,
        capacity: int,
        calculator: AlphaCalculator,
        device: torch.device = torch.device('cpu')
    ):
        self.capacity = capacity
        self.calculator = calculator
        self.device = device

    @abstractmethod
    def to_dict(self) -> dict: ...

    @abstractmethod
    def try_new_expr(self, expr: Expression) -> float: ...

    @abstractmethod
    def test_ensemble(self, calculator: AlphaCalculator) -> Tuple[float, float]: ...


class AlphaPool(AlphaPoolBase):
    def __init__(
        self,
        calculator: WeatherDataCalculator,
        capacity: int = 10,
        l1_alpha: float = 5e-3,
        ic_lower_bound: Optional[float] = None,
        device: torch.device = torch.device('cpu')
    ):
        self.capacity = capacity 
        super().__init__(capacity, calculator, device)

        self.size: int = 0
        self.rl_exprs: List[Optional[Expression]] = [None for _ in range(capacity + 1)]
        self.gp_exprs = []
        # self.weights: np.ndarray = np.zeros(capacity + 1)
        # self.single_ics: np.ndarray = np.zeros(capacity + 1)
        # self.mutual_ics: np.ndarray = np.identity(capacity + 1)
        self.weights: torch.tensor = torch.zeros(capacity + 1, requires_grad=False).to(self.device)
        self.single_ics: torch.tensor = torch.zeros(capacity + 1, requires_grad=False).to(self.device)
        self.mutual_ics: torch.tensor = torch.eye(capacity + 1, requires_grad=True).to(self.device)
        self.best_ic_ret: float = -1.
        self.l1_alpha = l1_alpha
        self.ic_lower_bound = ic_lower_bound or -1.
        self.eval_cnt = 0
        self.current_rl_to_gp = []
        

    @property
    def state(self) -> dict:
        return {
            "rl_exprs": list(self.rl_exprs[:self.size]),
            "gp_exprs": list(self.gp_exprs[:self.size]),
            "ics_ret": list(self.single_ics[:self.size]),
            "best_ic_ret": self.best_ic_ret,
            "weights": list(self.weights[:self.size])
        }

    # def to_dict(self) -> dict:
    #     return {
    #         "rl_exprs": [str(expr) for expr in self.rl_exprs[:self.size]],
    #         "gp_exprs": [str(expr) for expr in self.gp_exprs[:self.size]],
    #         "weights": list(self.weights[:self.size]),
    #     }
    
    @torch.no_grad()
    def to_dict(self) -> dict:
        weights = str(list(self.weights[:self.size].cpu().numpy()))
        return {
            "rl_exprs": [str(expr) for expr in self.rl_exprs[:self.size]],
            "gp_exprs": [str(expr) for expr in self.gp_exprs[:self.size]],
            "weights": weights,
        }
    
    def convert_rl_to_gp(self):
        current_rl_exprs = [str(expr) for expr in self.rl_exprs[:self.size]]   
        self.current_rl_to_gp = transform_expressions(current_rl_exprs)
        return self.current_rl_to_gp

    def add_gp_expression(self, expression_token):
        for value in expression_token:
            self.gp_exprs.append(value)
    
    def try_new_expr(self, expr: Expression) -> float:
        ic_ret, ic_mut = self._calc_ics(expr, ic_mut_threshold=0.99)
        # if ic_ret is None or ic_mut is None or np.isnan(ic_ret) or np.isnan(ic_mut).any():
        #     return 0.

        if ic_ret is None or ic_mut is None or torch.isnan(ic_ret) or torch.isnan(ic_mut).any():
            return 0.

        self._add_factor(expr, ic_ret, ic_mut)
        if self.size > 1:        
            new_weights = self._optimize(alpha=self.l1_alpha, lr=5e-4, n_iter=500)
            worst_idx = np.argmin(np.abs(new_weights))
            if worst_idx != self.capacity:
                self.weights[:self.size] = new_weights
            self._pop()

        new_ic_ret = self.evaluate_ensemble()
        increment = new_ic_ret - self.best_ic_ret
        if increment > 0:
            self.best_ic_ret = new_ic_ret
        self.eval_cnt += 1
        return new_ic_ret

    def _optimize(self, alpha: float, lr: float, n_iter: int) -> np.ndarray:
        if math.isclose(alpha, 0.): # no L1 regularization
            return self._optimize_lstsq() # very fast

        # ics_ret = torch.from_numpy(self.single_ics[:self.size]).to(self.device)
        # ics_mut = torch.from_numpy(self.mutual_ics[:self.size, :self.size]).to(self.device)
        # weights = torch.from_numpy(self.weights[:self.size]).to(self.device).requires_grad_()
        ics_ret = self.single_ics[:self.size]
        ics_mut = self.mutual_ics[:self.size, :self.size]
        weights = self.weights[:self.size]

        optim = torch.optim.Adam([weights], lr=lr)

        loss_ic_min = 1e9 + 7  # An arbitrary big value
        # best_weights = weights.cpu().detach().numpy()
        best_weights = weights.detach()

        iter_cnt = 0
        for it in count():
            ret_ic_sum = (weights * ics_ret).sum()
            mut_ic_sum = (torch.outer(weights, weights) * ics_mut).sum()
            loss_ic = mut_ic_sum - 2 * ret_ic_sum + 1
            loss_ic_curr = loss_ic.item()

            loss_l1 = torch.norm(weights, p=1)  # type: ignore
            loss = loss_ic + alpha * loss_l1
            optim.zero_grad()
            loss.backward()
            optim.step()

            if loss_ic_min - loss_ic_curr > 1e-6:
                iter_cnt = 0
            else:
                iter_cnt += 1

            if loss_ic_curr < loss_ic_min:
                # best_weights = weights.cpu().detach().numpy()
                best_weights = weights.detach()

                loss_ic_min = loss_ic_curr

            if iter_cnt >= n_iter or it >= 10000:
                break

        return best_weights

    @property
    def _under_thres_alpha(self) -> bool:
        if self.ic_lower_bound is None or self.size > 1:
            return False
        return self.size == 0 or abs(self.single_ics[0]) < self.ic_lower_bound

    def _calc_ics(
        self,
        expr: Expression,
        ic_mut_threshold: Optional[float] = None
    ) -> Tuple[float, Optional[List[float]]]:
        single_ic = self.calculator.calc_single_IC_ret(expr)
        if not self._under_thres_alpha and single_ic < self.ic_lower_bound:
            return single_ic, None

        # mutual_ics = []
        # for i in range(self.size):
        #     mutual_ic = self.calculator.calc_mutual_IC(expr, self.rl_exprs[i])
        #     if ic_mut_threshold is not None and mutual_ic > ic_mut_threshold:
        #         return single_ic, None
        #     mutual_ics.append(mutual_ic)

        mutual_ics = torch.zeros(self.size)
        for i in range(self.size):
            mutual_ic = self.calculator.calc_mutual_IC(expr, self.rl_exprs[i])
            if ic_mut_threshold is not None and mutual_ic > ic_mut_threshold:
                return single_ic, None
            mutual_ics[i] = mutual_ic

        return single_ic, mutual_ics
    
    @torch.no_grad()
    def _add_factor(
        self,
        expr: Expression,
        ic_ret: Tensor,
        ic_mut: List[Tensor]
    ):
        if self._under_thres_alpha and self.size == 1:
            self._pop()
        n = self.size
        self.rl_exprs[n] = expr
        self.single_ics[n] = ic_ret
        for i in range(n):
            self.mutual_ics[i][n] = self.mutual_ics[n][i] = ic_mut[i]
        self.weights[n] = ic_ret  # An arbitrary init value
        self.size += 1

    def _pop(self) -> None:
        if self.size <= self.capacity:
            return
        idx = np.argmin(np.abs(self.weights))
        self._swap_idx(idx, self.capacity)
        self.size = self.capacity

    @torch.no_grad()
    def _swap_idx(self, i, j) -> None:
        if i == j:
            return
        self.rl_exprs[i], self.rl_exprs[j] = self.rl_exprs[j], self.rl_exprs[i]
        self.single_ics[i], self.single_ics[j] = self.single_ics[j], self.single_ics[i]
        self.mutual_ics[:, [i, j]] = self.mutual_ics[:, [j, i]]
        self.mutual_ics[[i, j], :] = self.mutual_ics[[j, i], :]
        self.weights[i], self.weights[j] = self.weights[j], self.weights[i]
    
    def evaluate_ensemble(self) -> float:
        ic = self.calculator.calc_pool_IC_ret(self.rl_exprs[:self.size], self.weights[:self.size])
        return ic.item()
    
    def test_ensemble(self, calculator: AlphaCalculator) -> Tuple[float, float]:
        ic, rank_ic = calculator.calc_pool_all_ret(self.rl_exprs[:self.size], self.weights[:self.size])
        return ic.item(), rank_ic.item()