from alphagen.data.expression import *


MAX_EXPR_LENGTH = 20
MAX_EPISODE_LENGTH = 256

OPERATORS = [
    # Unary
    Abs,  # Sign,
    Log,
    # Binary
    Add, Sub, Mul, Div, Greater, Less,
    # Rolling
    Ref, Mean, Sum, Std, Var,  # Skew, Kurt,
    Max, Min,
    Med, Mad,  # Rank,
    Delta, WMA, EMA,
    # Pair rolling
    Cov, Corr
]

# hourly
DELTA_TIMES = [1, 2, 6, 12, 24]
CONSTANTS = [-24., -12., -6., -2., -1., -0.5, -0.01, 0.01, 0.5, 1., 2., 6., 12., 24.]

# daily
DELTA_TIMES_D = [1, 2, 3, 4, 5, 6, 7]
CONSTANTS_D = [-24., -12., -6., -2., -1., -0.5, -0.01, 0.01, 0.5, 1., 2., 6., 12., 24.]

# weekly
DELTA_TIMES_W = [1, 2]
CONSTANTS_W = [-24., -12., -6., -2., -1., -0.5, -0.01, 0.01, 0.5, 1., 2., 6., 12., 24.]


REWARD_PER_STEP = 0.

OPERATORS_str = [
    # Unary
    "Abs",  # Sign,
    "Log",
    # Binary
    "Add", "Sub", "Mul", "Div", "Greater", "Less",
    # Rolling
    "Ref", "Mean", "Sum", "Std", "Var",  # Skew, Kurt,
    "Max", "Min",
    "Med", "Mad",  # Rank,
    "Delta", "WMA", "EMA",
    # Pair rolling
    "Cov", "Corr"
]