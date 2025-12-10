# train_with_normalize.py
from my_env import ShipRLTuneLOSPIDEnv
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

# 1. 先包成向量环境（哪怕 n_envs=1 也必须包！）
def make_env():
    def _init():
        return ShipRLTuneLOSPIDEnv(
            train_test_flag=0,
            wind_flag=1, wind_speed=8, wind_dir=45,
            wave_flag=1, wave_height=2.5, wave_period=9,
            max_episode_steps=5000
        )
    return _init

# 5060 推荐开 2~4 个子进程（4 个最猛，显存刚好吃满）
n_envs = 4                                                   # 5060 完美！
env = DummyVecEnv([make_env() for _ in range(n_envs)])
env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=10.0)

model = SAC(
    "MlpPolicy", env,
    batch_size=1024,              # 5060 8GB 显存最舒服的值（别上 2048，会爆）
    train_freq=8,                 # 每 8 8 步训练一次（和 n_envs 保持一致最效率）
    gradient_steps=8,             # 每次训练 8 个 batch
    learning_starts=2000,
    buffer_size=500_000,          # 5060 不用开太大的 buffer
    learning_rate=5e-4,
    tau=0.01,
    gamma=0.99,
    device="cuda",
    verbose=1,
    tensorboard_log="./logs_5060/",
    # 小网络，跑得更快，显存更省，收敛不差
    policy_kwargs=dict(net_arch=[256, 256, 256])
)

model.learn(
    total_timesteps=5_000_000,
    callback=[
        CheckpointCallback(save_freq=50_000, save_path="./logs/models/", save_vecnormalize=True),
       # EvalCallback(eval_env, best_model_save_path="./logs/best/", eval_freq=50_000, n_eval_episodes=10)
    ]
)

# 4. 保存模型 + 归一化统计量（测试时必须一起加载！）
model.save("sac_ship_rl_los_pid_best")
env.save("vec_normalize.pkl")   # 关键！测试时要 load 这个