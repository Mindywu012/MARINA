import json
import os
from typing import Optional, Tuple
from datetime import datetime
import fire

import numpy as np
from sb3_contrib.ppo_mask import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from alphagen.data.calculator import AlphaCalculator

from alphagen.data.expression import *
from alphagen.models.alpha_pool import AlphaPool, AlphaPoolBase
from alphagen.rl.env.wrapper_daily import AlphaEnv_D
from alphagen.rl.policy import LSTMSharedNet
from alphagen.utils.random import reseed_everything
from alphagen.rl.env.core import AlphaEnvCore
from alphagen_qlib.calculator import WeatherDataCalculator
from gp_daily import GeneticProgram

class CustomCallback(BaseCallback):
    def __init__(self,
                 save_freq: int,
                 show_freq: int,
                 save_path: str,
                 valid_calculator: WeatherDataCalculator,
                 test_calculator: WeatherDataCalculator,
                 name_prefix: str = 'rl_model',
                 timestamp: Optional[str] = None,
                 verbose: int = 0):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.show_freq = show_freq
        self.save_path = save_path
        self.name_prefix = name_prefix

        self.valid_calculator = valid_calculator
        self.test_calculator = test_calculator

        if timestamp is None:
            self.timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
        else:
            self.timestamp = timestamp

    def _init_callback(self) -> None:
        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        assert self.logger is not None
        self.logger.record('pool/size', self.pool.size)
        self.logger.record('pool/best_ic_ret', self.pool.best_ic_ret)
        self.logger.record('pool/eval_cnt', self.pool.eval_cnt)
        ic_test, rank_ic_test = self.pool.test_ensemble(self.test_calculator)
        self.logger.record('test/ic', ic_test)
        self.logger.record('test/rank_ic', rank_ic_test)
        self.save_checkpoint()

    def save_checkpoint(self):
        path = os.path.join(self.save_path, f'{self.name_prefix}_{self.timestamp}', f'{self.num_timesteps}_steps')
        self.model.save(path)   # type: ignore
        if self.verbose > 1:
            print(f'Saving model checkpoint to {path}')
        with open(f'{path}_pool.json', 'w') as f:
            json.dump(self.pool.to_dict(), f)

    def show_pool_state(self):
        state = self.pool.state
        n = len(state['exprs'])
        print('---------------------------------------------')
        for i in range(n):
            weight = state['weights'][i]
            expr_str = str(state['exprs'][i])
            ic_ret = state['ics_ret'][i]
            print(f'> Alpha #{i}: {weight}, {expr_str}, {ic_ret}')
        print(f'>> Ensemble ic_ret: {state["best_ic_ret"]}')
        print('---------------------------------------------')

    @property
    def pool(self) -> AlphaPoolBase:
        return self.env_core.pool

    @property
    def env_core(self) -> AlphaEnvCore:
        return self.training_env.envs[0].unwrapped  # type: ignore

def main(
    seed: int = 0,
    instruments: str = "weatherdata",
    rl_capacity: int = 20,
    gp_capacity: int = 20,
    steps: int = 200_000,
    retrain_frequency = 25,
    batch_size: int=128,
    n_steps: int=2048
):
    reseed_everything(seed)

    device = torch.device('cuda:0')
    watertemp = Feature(TargetType.WaterTemperature)
    target = Ref(watertemp,-1)

    # You can re-implement AlphaCalculator instead of using QLibStockDataCalculator.
    print("load train data")
    data_train = WeatherData(instrument=instruments,
                            start_time='2000-01-15 00:00:00',
                            end_time='2021-12-30 00:00:00',
                            max_backtrack_days = 14,
                            max_future_days = 0,
                            provider_uri = "dataset/qilb_data/daily",
                            freq = "day"
                        )
    data_train_target = WeatherData(instrument=instruments,
                            start_time='2000-01-15 00:00:00',
                            end_time='2021-12-30 00:00:00',
                            features=[TargetType.WaterTemperature],
                            max_backtrack_days = 0,
                            max_future_days = 1,
                            provider_uri = "dataset/qilb_data/daily",
                            freq = "day"
                            )
    print("load valid data")
    data_valid = WeatherData(instrument=instruments,
                            start_time='2021-01-15 00:00:00',
                            end_time='2021-12-30 00:00:00',
                            max_backtrack_days = 14,
                            max_future_days = 0,
                            provider_uri = "dataset/qilb_data/daily",
                            freq = "day"
                            )
    data_valid_target = WeatherData(instrument=instruments,
                            start_time='2021-01-15 00:00:00',
                            end_time='2021-12-30 00:00:00',
                            max_backtrack_days = 0,
                            max_future_days = 1,
                            features=[TargetType.WaterTemperature],
                            provider_uri = "dataset/qilb_data/daily",
                            freq = "day"
                            )
    print("load test data")
    data_test = WeatherData(instrument=instruments,
                            start_time='2022-01-15 00:00:00',
                            end_time='2023-12-30 00:00:00',
                            max_backtrack_days = 14,
                            max_future_days = 0,
                            provider_uri = "dataset/qilb_data/daily",
                            freq = "day"
                            )
    data_test_target = WeatherData(instrument=instruments,
                            start_time='2022-01-15 00:00:00',
                            end_time='2023-12-30 00:00:00',
                            max_backtrack_days = 0,
                            max_future_days = 1,
                            features=[TargetType.WaterTemperature],
                            provider_uri = "dataset/qilb_data/daily",
                            freq = "day"
                            )
    calculator_train = WeatherDataCalculator(data_train, data_train_target, target)
    calculator_valid = WeatherDataCalculator(data_valid, data_valid_target, target)
    calculator_test = WeatherDataCalculator(data_test, data_test_target, target)
    
    name_prefix = f"retrain_frequency_{retrain_frequency}_rlc_{rl_capacity}_gpc_{gp_capacity}_steps_{steps}_batchsize_{batch_size}_seed_{seed}"
    timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
    print("parameters:", name_prefix)
    # gp encoder initialization
    gp_instructor = GeneticProgram(calculator_train, calculator_valid, calculator_test, logdir="_".join([name_prefix, timestamp]),\
                                    root="your_checkpoint_save_path",\
                                          topM=gp_capacity)
    
    pool = AlphaPool(
        capacity=rl_capacity,
        calculator=calculator_train,
        ic_lower_bound=None,
        l1_alpha=5e-3,
    )
    # train pipline
    gp_instructor.fit()
    pool.add_gp_expression(gp_instructor.expression_token)
    
    env = AlphaEnv_D(pool=pool, device=device, print_expr=False)
    
    checkpoint_callback = CustomCallback(
        save_freq=10000,
        show_freq=10000,
        save_path='your_checkpoint_save_path',
        valid_calculator=calculator_valid,
        test_calculator=calculator_test,
        name_prefix=name_prefix,
        timestamp=timestamp,
        verbose=1,
    )

    model = MaskablePPO(
        'MlpPolicy',
        env,
        policy_kwargs=dict(
            features_extractor_class=LSTMSharedNet,
            features_extractor_kwargs=dict(
                n_layers=2,
                d_model=128,
                dropout=0.1,
                device=device,
            ),
        ),
        n_steps = n_steps,
        gamma=1.,
        ent_coef=0.01,
        batch_size=batch_size,
        tensorboard_log='your_tensorboard_log_save_path',
        device=device,
        verbose=1,
    )
    # gp encoder initialization
    gp_instructor.intial_encoder(model.policy.parameters(), env.observation_space, n_layers=2,\
                                 d_model=128, dropout=0.1,\
                                    device=device)
    
    model.learn(
            gp_instructor = gp_instructor,
            pool = pool,
            retrain_gp_frequency = retrain_frequency,
            total_timesteps=steps,
            callback=checkpoint_callback,
            tb_log_name=f'{name_prefix}_{timestamp}',
        )


def fire_helper(
    seed: Union[int, Tuple[int]] = [1,],
    code: str = "weatherdata",
    rl_pool: int = 20,
    gp_pool: int = 20,
    step: int = 900000,
    retrain_frequency: int = 1,
    batch_size:int = 512,
    n_steps:int = 2048
):
    if isinstance(seed, int):
        seed = (seed, )
    default_steps = {
        10: 500_000,
        20: 300_000,
        50: 350_000,
        100: 400_000
    }
    for _seed in seed:
        
        main(_seed,
             code,
             rl_pool,
             gp_pool,
             default_steps[int(rl_pool)] if step is None else int(step),
             retrain_frequency,
             batch_size,
             n_steps # per n_steps every env 
             )


if __name__ == '__main__':
    fire.Fire(fire_helper)
