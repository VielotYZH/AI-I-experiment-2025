import numpy as np
import random
from collections import defaultdict
import heapq
import time
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ==========================================
# 1. 环境定义: 二维栅格地图(GridWorld)
# ==========================================
class GridWorld:
    def __init__(self, size=10, obstacle_density=0.2, seed=42):
        self.size = size
        self.density = obstacle_density
        self.start = (0, 0)
        self.goal = (size - 1, size - 1)
        np.random.seed(seed)
        random.seed(seed)
        self.grid = self._generate_map()
        self.state = self.start

        # 动作空间: 0上, 1下, 2左, 3右
        self.action_space = [0, 1, 2, 3]
        self.action_deltas = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}

    def _generate_map(self):
        # 0表示空地, 1表示障碍物
        grid = np.random.choice([0, 1], size=(self.size, self.size), p=[1-self.density, self.density])
        grid[self.start] = 0  # 设定起点为空地
        grid[self.goal] = 0  # 设定终点为空地
        return grid
    
    def reset(self):
        self.state = self.start
        return self.state
    
    def step(self, action):
        delta = self.action_deltas[action]
        next_state = (self.state[0] + delta[0], self.state[1] + delta[1])

        reward = -1  # 每走一步惩罚1, 鼓励最短路径
        done = False

        if next_state[0] < 0 or next_state[0] >= self.size or next_state[1] < 0 or next_state[1] >= self.size:
            # 边界检测
            reward = -5  # 撞墙惩罚
            next_state = self.state  #留在原地
        elif self.grid[next_state] == 1:
            # 障碍物检测
            reward = -10  # 撞障碍物惩罚
            next_state = self.state  # 留在原地
        elif next_state == self.goal:
            # 到达终点
            reward = 100  # 到达目标奖励
            done = True
            
        self.state = next_state
        return self.state, reward, done
    
# ==========================================
# 2. 强化学习算法: Q-Learning
# ==========================================
class QLearningAgent:
    def __init__(self, action_space, alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.action_space = action_space
        self.alpha = alpha  # 学习率
        self.gamma = gamma  # 折扣因子
        self.epsilon = epsilon  # 探索率
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        # 初始化Q表, 默认值为0
        self.q_table = defaultdict(lambda: np.zeros(len(self.action_space)))

    def choose_action(self, state, is_training=True):
        if is_training and random.uniform(0, 1) < self.epsilon:
            return random.choice(self.action_space)  # 探索
        else:
            return np.argmax(self.q_table[state])  # 利用
        
    def learn(self, state, action, reward, next_state, done):
        predict = self.q_table[state][action]
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_state])
        
        # Q-learning更新公式
        self.q_table[state][action] += self.alpha * (target - predict)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

# ==========================================
# 3. 传统搜索算法: A*算法(用于对比)
# ==========================================
def heuristic(a, b):
    # 曼哈顿距离
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def a_star(env):
    start = env.start
    goal = env.goal
    grid = env.grid

    frontier = []
    heapq.heappush(frontier, (0, start))
    came_from = {start: None}
    cost_so_far = {start: 0}

    action_deltas = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while frontier:
        _, current = heapq.heappop(frontier)

        if current == goal:
            break

        for dx, dy in action_deltas:
            next_node = (current[0] + dx, current[1] + dy)
            # 越界或碰到障碍物
            if next_node[0] < 0 or next_node[0] >= env.size or next_node[1] < 0 or next_node[1] >= env.size:
                continue
            if grid[next_node] == 1:
                continue

            new_cost = cost_so_far[current] + 1
            if next_node not in cost_so_far or new_cost < cost_so_far[next_node]:
                cost_so_far[next_node] = new_cost
                priority = new_cost + heuristic(goal, next_node)
                heapq.heappush(frontier, (priority, next_node))
                came_from[next_node] = current
    
    # 回溯路径
    if goal not in came_from:
        return []  # 无解
    
    current = goal
    path = []
    while current != start:
        path.append(current)
        current = came_from[current]
    path.append(start)
    path.reverse()
    return path

# ==========================================
# 4. 实验与可视化功能
# ==========================================
def train_rl(env, episodes=500, max_steps=200):
    agent = QLearningAgent(env.action_space)
    rewards_history = []

    start_time = time.time()
    for ep in range(episodes):
        state = env.reset()
        total_reward = 0
        for step in range(max_steps):
            action = agent.choose_action(state, is_training=True)
            next_state, reward, done = env.step(action)
            agent.learn(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            if done:
                break
        agent.decay_epsilon()
        rewards_history.append(total_reward)

    train_time = time.time() - start_time
    return agent, rewards_history, train_time

def get_rl_path(env, agent, max_steps=100):
    state = env.reset()
    path = [state]
    for _ in range(max_steps):
        action = agent.choose_action(state, is_training=False)
        state, _, done = env.step(action)
        if state != path[-1]:  # 避免撞墙原地踏步时的重复记录
            path.append(state)
        if done:
            break
    # 检查是否真正到达终点
    if path[-1] != env.goal:
        return []  # 未能找到路径
    return path

def visualize_results(env, path, rewards_history, title="Q-Learning Path"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 图1: 绘制地图和路径
    cmap = mcolors.ListedColormap(['white', 'black'])
    ax1.pcolormesh(env.grid[::-1], cmap=cmap, edgecolors='gray', linewidth=0.5)

    # 绘制起点和终点
    ax1.plot(env.start[1] + 0.5, env.size - env.start[0] - 0.5, 'gs', markersize=15, label='Start')
    ax1.plot(env.goal[1] + 0.5, env.size - env.goal[0] - 0.5, 'rs', markersize=15, label='Goal')

    # 绘制路径
    if path:
        y_coords = [env.size - p[0] - 0.5 for p in path]
        x_coords = [p[1] + 0.5 for p in path]
        ax1.plot(x_coords, y_coords, 'b-', linewidth=3, label='Path')
    
    ax1.set_title(title)
    ax1.set_aspect('equal')
    ax1.invert_yaxis()
    ax1.legend(loc='upper right')

    # 图2: 绘制训练收敛曲线
    if rewards_history:
        # 使用滑动平均平滑曲线
        window = max(1, len(rewards_history) // 20)
        smoothed_rewards = np.convolve(rewards_history, np.ones(window)/window, mode='valid')
        ax2.plot(rewards_history, alpha=0.3, color='blue', label='Episode Reward')
        ax2.plot(smoothed_rewards, color='red', label='Smoothed Reward')
        ax2.set_title('Training Reward Curve')
        ax2.set_xlabel('Episodes')
        ax2.set_ylabel('Total Reward')
        ax2.legend()

    plt.tight_layout()
    plt.show()

def experiment_comparison():
    print("=== 开始路径规划算法性能对比实验 ===")
    scenarios = [
        {"size": 10, "density": 0.1, "episodes": 400},
        {"size": 10, "density": 0.3, "episodes": 500},
        {"size": 20, "density": 0.1, "episodes": 2000},
        # 50*50规模下表格型Q-learning极难收敛, 仅作演示, 实际应使用DQN
        {"size": 50, "density": 0.1, "episodes": 20000}
    ]

    for i, cfg in enumerate(scenarios):
        print(f"\n[场景 {i+1}] 地图大小: {cfg['size']}x{cfg['size']}, 障碍物密度: {cfg['density']}")
        env = GridWorld(size=cfg['size'], obstacle_density=cfg['density'], seed=37+i)

        # 1. 运行A*算法
        start_t = time.time()
        path_astar = a_star(env)
        time_astar = time.time() - start_t
        len_astar = len(path_astar) - 1 if path_astar else -1

        # 2. 运行Q-learning
        print(f"正在训练Q-learning({cfg['episodes']}回合)...")
        agent, rewards, time_ql_train = train_rl(env, episodes=cfg['episodes'], max_steps=cfg['size']*5)

        start_t = time.time()
        path_ql = get_rl_path(env, agent, max_steps=cfg['size']*3)
        time_ql_infer = time.time() - start_t
        len_ql = len(path_ql) - 1 if path_ql else -1

        # 输出对比指标
        print(f"  [A*算法]  耗时: {time_astar*1000:.2f}ms | 找到路径: {'是' if len_astar>0 else '否'} | 路径长度: {len_astar}")
        print(f"  [Q-Learning] 训练耗时: {time_ql_train:.2f}s | 推理耗时: {time_ql_infer*1000:.2f}ms | 找到路径: {'是' if len_ql>0 else '否'} | 路径长度: {len_ql}")

        # 可视化当前场景
        if len_ql > 0:
            visualize_results(env, path_ql, rewards, title=f"Q-Learning Path ({cfg['size']}x{cfg['size']})")
        else:
            print("  注意: Q-learning未找到有效路径, 可能是训练回合数不足或该图被障碍物死锁.")

if __name__ == "__main__":
    # 执行对比实验
    experiment_comparison()