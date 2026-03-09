from collections import namedtuple

import numpy as np
from alphagen.data.expression import *


GenericOperator = namedtuple('GenericOperator', ['name', 'function', 'arity'])

unary_ops = [Abs, Log]
binary_ops = [Add, Sub, Mul, Div, Greater, Less]
rolling_ops = [Ref, Mean, Sum, Std, Var, Max, Min, Med, Mad, Delta, WMA, EMA]
rolling_binary_ops = [Cov, Corr]

def unary(cls):
    def _calc(a):
        n = len(a)
        return np.array([f'{cls.__name__}({a[i]})' for i in range(n)])

    return _calc


def binary(cls):
    def _calc(a, b):
        n = len(a)
        a = a.astype(str)
        b = b.astype(str)
        return np.array([f'{cls.__name__}({a[i]},{b[i]})' for i in range(n)])

    return _calc


def rolling(cls, day):
    def _calc(a):
        n = len(a)
        return np.array([f'{cls.__name__}({a[i]},{day})' for i in range(n)])

    return _calc


def rolling_binary(cls, day):
    def _calc(a, b):
        n = len(a)
        a = a.astype(str)
        b = b.astype(str)
        return np.array([f'{cls.__name__}({a[i]},{b[i]},{day})' for i in range(n)])

    return _calc

funcs_idx = []
delta_constant = [1, 2, 3, 4, 5, 6, 7]
funcs: List[GenericOperator] = []
for op in unary_ops:
    funcs_idx.append(op.__name__)
    funcs.append(GenericOperator(function=unary(op), name=op.__name__, arity=1))
for op in binary_ops:
    funcs_idx.append(op.__name__)
    funcs.append(GenericOperator(function=binary(op), name=op.__name__, arity=2))
for op in rolling_ops:
    for day in delta_constant:
        funcs_idx.append(op.__name__ + str(day))
        funcs.append(GenericOperator(function=rolling(op, day), name=op.__name__ + str(day), arity=1))
for op in rolling_binary_ops:
    for day in delta_constant:
        funcs_idx.append(op.__name__ + str(day))
        funcs.append(GenericOperator(function=rolling_binary(op, day), name=op.__name__ + str(day), arity=2))

# gplearn
features = ["PAR", "AirTemperature", "AirPressure", "WindSpeed"]
constants = [f'Constant({v})' for v in [-24., -12., -6., -2., -1., -0.5, -0.01, 0.01, 0.5, 1., 2., 6., 12., 24.]]
terminals = features + constants


