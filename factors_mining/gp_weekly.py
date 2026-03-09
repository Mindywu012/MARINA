import os
import json

from collections import Counter

import numpy as np
import torch

from alphagen.data.expression import *
from alphagen.models.alpha_pool import AlphaPool
from alphagen_generic.operators_weekly import funcs as generic_funcs
from alphagen_generic.operators_weekly import funcs_idx
from alphagen_generic.features import *
from alphagen_qlib.calculator import WeatherDataCalculator
from gplearn.fitness import make_fitness
from gplearn.functions import make_function
from gplearn.genetic import SymbolicRegressor
from alphagen.rl.env.wrapper_weekly import token2action, action2token
from alphagen_generic.convert_to_rpn import convert_expression_to_sequence as con_exp_to_seq
from alphagen.rl.policy import LSTMSharedNet

cache = {} # keep gp result
generation = 0

train_calculator_:WeatherDataCalculator = None
def _metric(x, y, weight):
    key = y[0]

    if key in cache:
        return cache[key]
    token_len = key.count('(') + key.count(')')
    if token_len > 20:
        return -1.

    expr = eval(key)
    try:
        ic = train_calculator_.calc_single_IC_ret(expr).cpu().numpy().item()
    except OutOfDataRangeError:
        ic = -1.
    if np.isnan(ic):
        ic = -1.
    cache[key] = ic
    return ic

def try_single(topM, calculator_valid:WeatherDataCalculator, calculator_test:WeatherDataCalculator): # test topM factor results
    top_key = Counter(cache).most_common(topM)
    ic_valids, ric_valids = [], []
    ic_tests, ric_tests = [], []
    for ex, ic in top_key:
        expr = eval(ex)
        ic_valid, ric_valid = calculator_valid.calc_single_all_ret(expr)
        ic_test, ric_test = calculator_test.calc_single_all_ret(expr)
        ic_valids.append(ic_valid.cpu().numpy().item())
        ric_valids.append(ric_valid.cpu().numpy().item())
        ic_tests.append(ic_test.cpu().numpy().item())
        ric_tests.append(ric_test.cpu().numpy().item())
    ic_valids = np.array(ic_valids)
    ric_valids = np.array(ric_valids)
    ic_tests = np.array(ic_tests)
    ric_tests = np.array(ric_tests)

    return {'ic_test': ic_tests.mean(),
            'ic_valid': ic_valids.mean(),
            'ric_test': ric_tests.mean(),
            'ric_valid': ric_valids.mean()}

class GeneticProgram:
    def __init__(self,
                train_calculator: WeatherDataCalculator,
                valid_calculator:WeatherDataCalculator,
                test_calculator:WeatherDataCalculator,
                logdir,
                seed = 4,
                topM = 10,
                alpha = 0.1,
                population_size=1000,
                generations=31,
                tournament_size=600,
                stopping_criteria=1.,
                p_crossover=0.3,
                p_subtree_mutation=0.1,
                p_hoist_mutation=0.01,
                p_point_mutation=0.1,
                p_point_replace=0.6,
                max_samples=0.9,
                verbose=1,
                parsimony_coefficient=0.,
                n_jobs=1
                ) -> None:
        self.topM = topM
        global train_calculator_
        train_calculator_ = train_calculator
        self.valid_calculator = valid_calculator
        self.test_calculator = test_calculator
        self.funcs = [make_function(**func._asdict()) for func in generic_funcs]
        self.func_idx = funcs_idx
        self.metric = make_fitness(function=_metric, greater_is_better=True)
        self.call_back = self.save_gp_result
        self.popultion_size = population_size
        self.generations = generations
        self.tournament_size = tournament_size
        self.stopping_criteria = stopping_criteria
        self.p_crossover = p_crossover
        self.p_subtree_mutation=p_subtree_mutation
        self.p_hoist_mutation=p_hoist_mutation
        self.p_point_mutation=p_point_mutation
        self.p_point_replace=p_point_replace
        self.max_samples=max_samples
        self.verbose=verbose
        self.parsimony_coefficient=parsimony_coefficient
        self.m = 0.99
        self.seqlen = 20
        self.seed = seed
        self.n_jobs = n_jobs
        self.alpha = alpha 
        self.times = 1
        self.dir = "your_checkpoint_save_path/gp_results/{}".format(logdir)
        self.__initgp__()
        self.__init_features__()
    
    def __init_features__(self):
        features = ["PAR", "AirTemperature", "AirPressure", "WindSpeed"]
        constants = [f'Constant({v})' for v in [-24., -12., -6., -2., -1., -0.5, -0.01, 0.01, 0.5, 1., 2., 6., 12., 24.]]
        terminals = features + constants

        self.train_x = np.array([terminals])
        self.train_y = np.array([[1]])
    
    def __initgp__(self):
        self.regression = SymbolicRegressor(population_size=self.popultion_size,
                               generations=self.generations,
                               tournament_size=self.tournament_size,
                               stopping_criteria=self.stopping_criteria,
                               p_crossover=self.p_crossover,
                               p_subtree_mutation=self.p_subtree_mutation,
                               p_hoist_mutation=self.p_hoist_mutation,
                               p_point_mutation=self.p_point_mutation,
                               p_point_replace=self.p_point_replace,
                               max_samples=self.max_samples,
                               verbose=self.verbose,
                               parsimony_coefficient=self.parsimony_coefficient,
                               random_state=self.seed,
                               function_set=self.funcs,
                               metric=self.metric,
                               const_range=None,
                               n_jobs=self.n_jobs)
    @torch.no_grad() 
    def intial_encoder(self, parameters_q, observation_space, n_layers=2, d_model=128, dropout=0.2, device="cuda:0"):
        self.encoder = LSTMSharedNet(observation_space, n_layers, d_model, dropout, device).to(device)
        self.alpha = torch.tensor(self.alpha).to(device)
        for param_q, param_k in zip(parameters_q, self.encoder.parameters()
            ):
            param_k.data.copy_(param_q.data)  # initialize
            param_k.requires_grad = False  # not update by gradient
        input = torch.tensor(self.gp_action_number).to(device)
        self.gp_action_embedding = self.encoder(input)
    
    @torch.no_grad()
    def update_encoder(self, parameters_q):
        """
        Momentum update of the key encoder
        """
        for param_q, param_k in zip(
            parameters_q, self.encoder.parameters()
        ):
            param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)
        input = torch.tensor(self.gp_action_number).to(param_k.device)
        self.gp_action_embedding = self.encoder(input)

    def similarity(self, feature):
        # cosine similarity
        dot_product = torch.matmul(self.gp_action_embedding, feature.T)
        norm_tensor1 = torch.linalg.norm(feature)
        norm_tensor2 = torch.linalg.norm(self.gp_action_embedding, axis=1, keepdims=True)
        cosine_sim = dot_product / (norm_tensor1 * norm_tensor2)
        max_value = self.alpha * cosine_sim.max()
        return max_value

    def save_gp_result(self):
        global generation
        generation += 1
        res = (
            [{'pool': self.topM, 'res': try_single(self.topM, self.valid_calculator, self.test_calculator)}]
        )
        
        dir_ = os.path.join(self.dir,'{}'.format(self.times))
        os.makedirs(dir_, exist_ok=True)
        if generation % 2 == 0:
            with open(f'{dir_}/{generation}.json', 'w') as f:
                json.dump({'cache': cache, 'res': res}, f)
    
    def build_PRN(self, topk_program):
        self.gp_action_number = []
        self.expression_token = topk_program
        for k in topk_program: 
            sequence = con_exp_to_seq(k)
            action = []
            for token in sequence:
                action.append(token2action(token))
            
            if len(action) < self.seqlen:
                action += [0] * (self.seqlen - len(action))
            elif len(action) > self.seqlen:
                action = action[:self.seqlen]
            self.gp_action_number.append(action)

    def refit(self, initial_program):
        self.times +=1
        global cache
        cache = {} 
        self.regression.fit(self.train_x, self.train_y, initial_program, self.func_idx, callback=self.call_back)
        
        topk_program = Counter(cache).most_common(self.topM)
        
        expr = []
        for program,ic in topk_program:
            expr.append(str(program))
        
        self.build_PRN(expr)

    def fit(self):
        self.regression.fit(self.train_x, self.train_y, initial_program = [], func_idx =[], callback=self.call_back)
        topk_program = Counter(cache).most_common(self.topM)
        
        expr = []
        for program,ic in topk_program:
            expr.append(str(program))
        self.build_PRN(expr)
        
if __name__ == "__main__":
    from datetime import datetime
    print("load train data")
    instruments = "weatherdata"
    timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
    data_train = WeatherData(instrument=instruments,
                            start_time='2018-01-05 00:00:00',
                            end_time='2021-12-26 23:00:00',
                            max_backtrack_days = 96,
                            max_future_days = 96,
                        )
    data_train_target = WeatherData(instrument=instruments,
                            start_time='2018-01-06 00:00:00',
                            end_time='2021-12-27 23:00:00',
                            features=[TargetType.WaterTemperature],
                            )
    print("load valid data")
    data_valid = WeatherData(instrument=instruments,
                            start_time='2022-01-05 00:00:00',
                            end_time='2022-12-26 23:00:00',
                            max_backtrack_days = 96,
                            max_future_days = 96,
                            )
    data_valid_target = WeatherData(instrument=instruments,
                            start_time='2022-01-06 00:00:00',
                            end_time='2022-12-27 23:00:00',
                            features=[TargetType.WaterTemperature],
                            )
    print("load test data")
    data_test = WeatherData(instrument=instruments,
                            start_time='2023-01-05 00:00:00',
                            end_time='2023-12-26 23:00:00',
                            max_backtrack_days = 96,
                            max_future_days = 96,
                            )
    data_test_target = WeatherData(instrument=instruments,
                            start_time='2023-01-06 00:00:00',
                            end_time='2023-12-27 23:00:00',
                            features=[TargetType.WaterTemperature],
                            )
    calculator_train = WeatherDataCalculator(data_train, data_train_target, target)
    calculator_valid = WeatherDataCalculator(data_valid, data_valid_target, target)
    calculator_test = WeatherDataCalculator(data_test, data_test_target, target)
    
    gp_ = GeneticProgram(calculator_train, calculator_valid, calculator_test, timestamp)
    res = gp_.fit()

        