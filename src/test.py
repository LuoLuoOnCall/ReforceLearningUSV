import torch
import Box2D
import gymnasium as gym

env = gym.make("LunarLander-v3", render_mode="rgb_array")
print("Box2D + Gymnasium 完美运行！")
print(f"CUDA 可用: {torch.cuda.is_available()}")
print(f"CUDA 版本: {torch.version.cuda}")
print(f"GPU 名字: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else '无'}")
env.close()