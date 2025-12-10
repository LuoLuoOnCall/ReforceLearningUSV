import numpy as np
from typing import Tuple

class ALOSGuidance:
    def __init__(
        self,
        waypoints: np.ndarray,
        R_switch: float,
        Delta: float,
        gamma: float = 0.1,
    ):
        """
        Parameters
        ----------
        waypoints : np.ndarray, shape (N, 2)
            路径点 [x, y]，按顺序排列，单位：m
        R_switch : float
            切换半径（切换到下一个路径点的最小距离）
        Delta : float
            Look-ahead distance (Δ)，越大越平滑
        gamma : float
            自适应增益 γ，推荐 0.05 ~ 0.5（越大估计越快）
        """
        if R_switch <= 0:
            raise ValueError("R_switch must be > 0")
        if Delta <= 0:
            raise ValueError("Delta must be > 0")

        # 检查路径点间距是否大于切换半径
        dists = np.sqrt(np.sum(np.diff(waypoints, axis=0)**2, axis=1))
        if np.any(dists < R_switch):
            raise ValueError("All waypoint segments must be longer than R_switch")

        self.waypoints = waypoints.astype(float)
        self.R_switch = float(R_switch)
        self.Delta = float(Delta)
        self.gamma = float(gamma)

        # 持久化状态（相当于 MATLAB 的 persistent）
        self.reset()

    def reset(self):
        self.k = 0                                      # 当前激活的 waypoint 索引（从0开始）
        self.xk = self.waypoints[0, 0]
        self.yk = self.waypoints[0, 1]
        self.beta_hat = 0.0                             # 侧滑角估计值（crab angle）
        print(f"ALOS initialized -> Active waypoint {self.k+1}: ({self.xk:.2f}, {self.yk:.2f})")

    def _get_next_waypoint(self) -> Tuple[float, float]:
        if self.k + 1 < len(self.waypoints):
            return self.waypoints[self.k + 1]
        else:
            # 最后一段外推一个超大点，保持航向
            dx = self.waypoints[-1, 0] - self.waypoints[-2, 0]
            dy = self.waypoints[-1, 1] - self.waypoints[-2, 1]
            length = np.hypot(dx, dy)
            if length == 0:
                return self.waypoints[-1]
            direction = np.array([dx, dy]) / length
            far_point = self.waypoints[-1] + direction * 1e8
            return far_point[0], far_point[1]

    def update(
        self,
        pos_x: float,
        pos_y: float,
        R_switch: float,
        dt: float
    ) -> Tuple[float, float, int, float]:
        """
        主更新函数（每控制周期调用一次）

        Parameters
        ----------
        pos_x, pos_y : float
            当前位置（NED坐标系）
        R_switch : float
            切换半径（切换到下一个路径点的最小距离）
        dt : float
            时间步长（s）

        Returns
        -------
        psi_ref : float
            期望航向角（rad，相对于北）
        beta_hat : float
            当前侧滑角估计值（rad）
        k_active : int
            当前激活的 waypoint 索引（从1开始，便于显示）
        y_e : float
            当前横向误差（cross-track error，m）
        """
        x, y = float(pos_x), float(pos_y)

        self.R_switch = float(R_switch)
        # === 1. 获取下一路径点 ===
        xk_next, yk_next = self._get_next_waypoint()

        # === 2. 计算路径切向角 π_p ===
        pi_p = np.arctan2(yk_next - self.yk, xk_next - self.xk)

        # === 3. 计算 along-track 和 cross-track 误差 ===
        e = np.array([x - self.xk, y - self.yk])
        R_pi = np.array([[np.cos(pi_p), np.sin(pi_p)],
                         [-np.sin(pi_p), np.cos(pi_p)]])  # 旋转矩阵
        x_e, y_e = R_pi @ e                                 # x_e: along-track, y_e: cross-track

        # === 4. 路径点切换逻辑 ===
        path_length = np.hypot(xk_next - self.xk, yk_next - self.yk)
        if (path_length - x_e < self.R_switch) and (self.k + 1 < len(self.waypoints)):
            self.k += 1
            self.xk = self.waypoints[self.k, 0]
            self.yk = self.waypoints[self.k, 1]
            print(f"---> Switch to waypoint {self.k+1}: ({self.xk:.2f}, {self.yk:.2f})")

        # === 5. ALOS 制导律核心 ===
        # 期望航向
        psi_ref = pi_p - self.beta_hat - np.arctan2(y_e, self.Delta)

        # 自适应侧滑角更新律（全局指数稳定）
        beta_dot = self.gamma * self.Delta * y_e / np.sqrt(self.Delta**2 + y_e**2)
        self.beta_hat += dt * beta_dot

        # 归一化到 [-pi, pi]
        psi_ref = (psi_ref + np.pi) % (2 * np.pi) - np.pi

        return psi_ref, self.beta_hat, self.k + 1, y_e
