# sb3_wp_track.py
import os
import re
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO, A2C, DQN, SAC, TD3  # 根据你训练的算法选
from new_src.my_env import ShipRLTuneLOSPIDEnv as ShipPathFollowingEnv # 改成你 env 的文件名



def sb3_wp_track(model_name,
                 wind_flag=0, wind_speed=0, wind_dir=0,
                 wave_flag=0, wave_height=0, wave_period=0, wave_dir=0,
                 npoints=None, x_wp=None, y_wp=None, psi0=None,
                 traj_str='', xdes=None, ydes=None):
   
    model_dir = f'saved_models/{model_name}'
    if not os.path.exists(model_dir):
        raise ValueError(f"模型文件夹不存在: {model_dir}")

    # 自动找所有 .zip 模型文件
    model_files = [f for f in os.listdir(model_dir) if f.endswith('.zip')]
    regex = re.compile(rf'{model_name}_ep_')
    model_files = [f for f in model_files if regex.match(f)]  # 保留带 ep_ 的
    model_files.sort()  # 按名字排序

    print(f"找到 {len(model_files)} 个模型: {model_files}")

    # 小船轮廓（和你原来完全一样）
    x_ship = np.array([-0.5, -0.5, 0.25, 0.5, 0.25, -0.5, -0.5, 0.5, 0.25, 0, 0])
    y_ship = 16.1 / 230 * np.array([-1, 1, 1, 0, -1, -1, 0, 0, 1, 1, -1])

    for model_file in model_files:
        model_path = os.path.join(model_dir, model_file)
        print(f"\n正在测试: {model_file}")

        # 自动识别算法（支持 PPO/A2C/SAC/TD3/DQN）
        if 'sac' in model_file.lower():
            model = SAC.load(model_path)
        elif 'td3' in model_file.lower():
            model = TD3.load(model_path)
        elif 'a2c' in model_file.lower():
            model = A2C.load(model_path)
        elif 'dqn' in model_file.lower():
            model = DQN.load(model_path)
        else:
            model = PPO.load(model_path)  # 默认 PPO

        # 创建环境（和你原来参数完全一致）
        env = ShipPathFollowingEnv(
            train_test_flag=1,
            wind_flag=wind_flag, wind_speed=wind_speed, wind_dir=wind_dir,
            wave_flag=wave_flag, wave_height=wave_height,
            wave_period=wave_period, wave_dir=wave_dir,
            test_x_waypoints=x_wp,
            test_y_waypoints=y_wp,
            nwp=npoints,
            initial_obs_state=[1.0, 0.0, 0.0, x_wp[0], y_wp[0], psi0, 0.0],
        )

        obs, _ = env.reset()
        done = False

        while not done:
            action, _states = model.predict(obs, deterministic=True)  # 关键！deterministic
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        # === 画图（和你原来一模一样）===
        plt.figure(figsize=(10, 8))
        plt.plot(env.x_traj, env.y_traj, 'b-', linewidth=2, label='实际航迹')
        plt.plot(xdes, ydes, 'g--', linewidth=2, label='期望轨迹')
        plt.scatter(x_wp, y_wp, c='red', s=80, label='航路点', zorder=5)
        plt.plot(x_wp[0], y_wp[0], 'ro', markersize=12, label='起点')

        # 画小船（每隔一段画一次）
        m = 9
        indices = np.linspace(0, len(env.x_traj)-1, m, dtype=int)
        for i in indices[1:]:
            psi = env.psi_traj[i] if hasattr(env, 'psi_traj') else env.state[5]
            rot_matrix = np.array([[np.cos(psi), -np.sin(psi)],
                                   [np.sin(psi),  np.cos(psi)]])
            ship_points = np.stack((x_ship, y_ship))
            rotated = rot_matrix @ ship_points
            x_plot = env.x_traj[i] + rotated[0]
            y_plot = env.y_traj[i] + rotated[1]
            plt.plot(x_plot, y_plot, 'r-', linewidth=1.5)

        plt.xlabel("X / Lpp")
        plt.ylabel("Y / Lpp")
        plt.axis('equal')
        plt.grid(True, linewidth=1)
        plt.gca().invert_yaxis()  # Y 轴反转（船舶坐标系习惯）
        plt.legend(loc='upper right')

        # 标题和保存
        if wind_flag == 0 and wave_flag == 0:
            plt.title('Circle Tracking')
            save_name = f"{traj_str}_{model_file[:-4]}.svg"
        else:
            title = f'V_w={wind_speed} m/s, β_w={wind_dir}°'
            if wave_flag:
                title += f', H_w={wave_height}m, T_w={wave_period}s'
            plt.title(title)
            save_name = f"{traj_str}_{model_file[:-4]}_WS{wind_speed}_WD{wind_dir}.svg"

        os.makedirs(f"{model_dir}/plots", exist_ok=True)
        plt_path = f"{model_dir}/plots/{save_name}"
        plt.savefig(plt_path, dpi=600, bbox_inches='tight')
        print(f"图已保存: {plt_path}")

        # 计算 RMSE（横向误差）
        if hasattr(env, 'cross_trk_err_traj') and len(env.cross_trk_err_traj) > 0:
            rmse = np.sqrt(np.mean(np.square(env.cross_trk_err_traj)))
            print(f"RMSE (Cross-track Error): {rmse:.4f} m")
        else:
            print("Warning: 无横向误差记录")

        plt.close()

    print("所有模型测试完成！")