import numpy as np
import gymnasium as gym
from gymnasium import spaces
from scipy.integrate import solve_ivp
import kcs  # 你的 KCS 船模
from ALOS import ALOSGuidance

class ShipRLTuneLOSPIDEnv(gym.Env):
    """
    RL 调节 LOS + PID 参数的船舶路径跟踪环境
    实船最推荐方案：舵角平滑、可解释、精度高、舵机不烧
    """
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(
        self,
        train_test_flag=0,        # 0=训练随机点，1=测试固定航路点
        wind_flag=0, wind_speed=0, wind_dir=0,
        wave_flag=0, wave_height=0, wave_period=0, wave_dir=0,
        test_x_waypoints=None, test_y_waypoints=None,
        nwp=None, initial_obs_state=None,
        max_episode_steps=3000,   # 防止无限走
    ):
        super().__init__()

        # === 动作空间：RL 输出 3 个连续参数 ===
        # [0] LOS lookahead distance (m)      → 5 ~ 50
        # [1] PID Kp                         → 0.5 ~ 4.0
        # [2] PID Kd                         → 0.0 ~ 3.0
        self.action_space = spaces.Box(
            low=np.array([5.0,  0.5, 0.0], dtype=np.float32),
            high=np.array([50.0, 4.0, 3.0], dtype=np.float32),
            dtype=np.float32
        )

        # === 观测空间（和你原来一致，4维）===
        self.observation_space = spaces.Box(
            low=np.array([-30, -np.pi, 0, -2], dtype=np.float32),
            high=np.array([30, np.pi, 100, 2], dtype=np.float32),
            dtype=np.float32
        )

        # 参数
        self.train_test_flag = train_test_flag
        self.wind_flag, self.wind_speed, self.wind_dir = wind_flag, wind_speed, wind_dir
        self.wave_flag, self.wave_height, self.wave_period, self.wave_dir = (
            wave_flag, wave_height, wave_period, wave_dir
        )
        self.test_x_waypoints = test_x_waypoints
        self.test_y_waypoints = test_y_waypoints
        self.nwp = nwp
        self.initial_obs_state = initial_obs_state
        self.max_episode_steps = max_episode_steps

        self.current_step = 0
        self.wp_counter = 1
        self.state = np.zeros(7, dtype=np.float32)  # u,v,r,x,y,psi,delta
        self.kff = 0.5  # 侧滑角前馈增益
        self.dt = 0.3   # 控制周期（和积分步长一致
        self.integral_limit = 10
        # 轨迹记录（测试用）
        self.reset_trajectory()

    def reset_trajectory(self):
        self.x_traj = []; self.y_traj = []; self.psi_traj = []
        self.delta_traj = []; self.action_traj = []
        self.cte_traj = []; self.heading_err_traj = []; self.distance_traj = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.wp_counter = 1
        self.reset_trajectory()

        if self.train_test_flag == 0:
            self.state = np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            radius = np.random.uniform(20, 80)
            theta = np.random.uniform(0, 2*np.pi)
            self.x_goal = radius * np.cos(theta)
            self.y_goal = radius * np.sin(theta)
        else:
            self.state = np.array(self.initial_obs_state, dtype=np.float32)
            self.x_goal = self.test_x_waypoints[1]
            self.y_goal = self.test_y_waypoints[1]

        # 初始观测
        y_e = 0.0
        heading_err = 0.0
        distance = np.hypot(self.x_goal - self.state[3], self.y_goal - self.state[4])
        obs = np.array([y_e, heading_err, distance, self.state[2]], dtype=np.float32)
        return obs, {}

    def step(self, action):
        self.current_step += 1

        # === RL 输出参数 ===
        lookahead = float(action[0])   # 5~50m
        Kp = float(action[1])          # 0.5~4.0
        Ki = float(action[2])          # 0.0~3.0

        # === 当前位置和目标 ===
        x, y, psi = self.state[3], self.state[4], self.state[5]
        x_goal, y_goal = self.x_goal, self.y_goal
        # === ALOS 制导器实例化 ===
        psi_ref, beta_hat, k_active, y_e = ALOSGuidance.update(x, y, lookahead, 0.3)

        heading_err = psi_ref - psi
        heading_err = (heading_err + np.pi) % (2 * np.pi) - np.pi

        # Step 3: 经典航向 PID（P + I + D）
        P = Kp * heading_err
        I = Ki * self.integral_err                 # integral_err 是类里累计的积分项
        feedforward = self.kff * beta_hat                # Kff 通常 1.5~3.0（实船调）

        delta_cmd = np.clip(P + I + feedforward, -35.0, 35.0)   # 先限幅（度）
        delta_cmd = delta_cmd * np.pi / 180.0                              # 再转弧度

        # 更新积分项（带防饱和）
        self.integral_err += heading_err * self.dt
        self.integral_err = np.clip(self.integral_err, -self.integral_limit, self.integral_limit)
        
        # === 记录 RL 动作（参数）===
        if self.train_test_flag == 1:
            self.action_traj.append([lookahead, Kp, Ki])

        # === 船模积分一步（0.3s）===
        sol = solve_ivp(
            lambda t, y: kcs.KCS_ode(t, y, delta_cmd,
                                    wind_flag=self.wind_flag, wind_speed=self.wind_speed, wind_dir=self.wind_dir,
                                    wave_flag=self.wave_flag, wave_height=self.wave_height,
                                    wave_period=self.wave_period, wave_dir=self.wave_dir),
            (0, 0.3), self.state, t_eval=[0.3]
        )
        self.state = sol.y[:, -1].astype(np.float32)
        self.state[5] = self.state[5] % (2 * np.pi)  # psi 归一化

        # === 更新距离 ===
        distance = np.hypot(x_goal - self.state[3], y_goal - self.state[4])

        # === 奖励函数（重点鼓励小 CTE + 平滑控制）===
        r_cte   = np.exp(-0.1 * abs(y_e))           # CTE 越小越好
        r_head  = np.exp(-8.0 * abs(heading_err))   # 航向对准
        r_dist  = -0.02 * distance                  # 靠近目标
        r_act   = -0.001 * (Kp**2 + Ki**2)          # 惩罚参数太大（防抖）
        reward = r_cte + 0.8*r_head + r_dist + r_act

        # === 记录轨迹 ===
        if self.train_test_flag == 1:
            self.x_traj.append(self.state[3])
            self.y_traj.append(self.state[4])
            self.psi_traj.append(self.state[5])
            self.delta_traj.append(np.rad2deg(delta_cmd))
            self.cte_traj.append(y_e)
            self.heading_err_traj.append(heading_err)
            self.distance_traj.append(distance)

        # === 终止条件 ===
        terminated = False
        if distance <= 1.0:  # 到达当前航路点
            reward += 50
            if self.train_test_flag == 1 and self.wp_counter < self.nwp - 1:
                self.wp_counter += 1
                self.x_goal = self.test_x_waypoints[self.wp_counter]
                self.y_goal = self.test_y_waypoints[self.wp_counter]
                print(f"Waypoint {self.wp_counter} reached!")
            else:
                terminated = True

        truncated = self.current_step >= self.max_episode_steps or abs(y_e) > 30

        obs = np.array([y_e, heading_err, distance, self.state[2]], dtype=np.float32)
        info = {"cte": y_e, "distance": distance}

        return obs, reward, terminated, truncated, info

    def render(self):
        pass