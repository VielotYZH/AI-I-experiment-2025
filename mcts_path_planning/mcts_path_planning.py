import numpy as np
import random
import time
import heapq
import math
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

# ==========================================
# 1. 环境构建
# ==========================================
class GridMap:
    def __init__(self, width, height, obstacle_density):
        self.width = width
        self.height = height
        self.grid = np.zeros((height, width), dtype=int)
        self.start = (0, 0)
        self.goal = (width - 1, height - 1)
        self._generate_obstacles(obstacle_density)
        
    def _generate_obstacles(self, density):
        # 随机生成障碍物
        num_obstacles = int(self.width * self.height * density)
        count = 0
        while count < num_obstacles:
            x = random.randint(0, self.width - 1)
            y = random.randint(0, self.height - 1)
            # 确保起点和终点不是障碍物且生成的障碍物位置不重复
            if (x, y) != self.start and (x, y) != self.goal and self.grid[y, x] == 0:
                self.grid[y ,x] = 1
                count += 1

    def is_valid(self, x, y):
        # 检查坐标是否在地图内且不是障碍物
        return 0 <= x < self.width and 0 <= y < self.height and self.grid[y,  x] == 0
    
    def get_neighbors(self, state):
        x, y = state
        neighbors = []
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nx, ny = x + dx, y + dy
            if self.is_valid(nx, ny):
                neighbors.append((nx, ny))
        return neighbors
    
    def heuristic(self, state):
        # 曼哈顿距离
        return abs(state[0] - self.goal[0]) + abs(state[1] - self.goal[1])
    
# ==========================================
# 2. 传统基线算法(A* & Dijkstra)
# ==========================================
def astar_or_dijkstra(env, use_heuristic=True):
    start_time = time.time()
    open_set = []
    heapq.heappush(open_set, (0, env.start))
    came_from = {}
    g_score = {env.start: 0}
    explored_nodes = 0

    while open_set:
        _, current = heapq.heappop(open_set)
        explored_nodes += 1

        if current == env.goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(env.start)
            return path[::-1], explored_nodes, time.time() - start_time
        
        for neighbor in env.get_neighbors(current):
            tentative_g = g_score[current] + 1
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                h = env.heuristic(neighbor) if use_heuristic else 0
                f_score = tentative_g + h
                heapq.heappush(open_set, (f_score, neighbor))

    return None, explored_nodes, time.time() - start_time

# ==========================================
# 3. 蒙特卡洛树搜索(MCTS)
# ==========================================
class MCTSNode:
    def __init__(self, state, parent=None):
        self.state = state
        self.parent = parent
        self.children = []
        self.visits = 0
        self.value = 0.0
        self.untried_moves = None  # 延迟初始化
    
    def is_fully_expanded(self):
        return self.untried_moves is not None and len(self.untried_moves) == 0
    
    def is_terminal(self, env):
        return self.state == env.goal
    
    def get_ancestors_states(self):
        # 获取当前节点的所有祖先状态, 用于绝对防环
        states = set()
        node = self
        while node is not None:
            states.add(node.state)
            node = node.parent
        return states
    
class MCTS:
    def __init__(self, env, iterations=10000, max_rollout_depth=150, exploration_weight=2.0):
        self.env = env
        self.iterations = iterations
        self.max_rollout_depth = max_rollout_depth
        self.c = exploration_weight
        self.root = MCTSNode(env.start)

    def search(self, enable_vis=False, vis_func=None):
        start_time = time.time()

        for i in range(self.iterations):
            #1. Selction
            node = self._select(self.root)

            # 2. Expansion
            if not node.is_terminal(self.env):
                node = self._expand(node)

            # 3. Simulation
            reward = self._simulate(node)

            # 4. Backpropagation
            self._backpropagate(node, reward)

            # 动态可视化
            if enable_vis and vis_func and i % 500 == 0:
                vis_func(self.root, i)

        path = self._extract_path()
        return path, self.root.visits, time.time() - start_time
            
    def _select(self, node):
        while not node.is_terminal(self.env):
            if node.untried_moves is None:
                # 首次访问, 初始化可拓展动作(避免走回头路)
                neighbors = self.env.get_neighbors(node.state)
                ancestors = node.get_ancestors_states()
                node.untried_moves = [n for n in neighbors if n not in ancestors]

            if not node.is_fully_expanded():
                return node
            
            # 所有的子节点都扩展了, 使用UCT选择
            if not node.children:
                return node  # 死胡同
            
            def ucb_score(child):
                # 如果一个节点已经完全扩展, 且没有任何子节点(真正的死胡同), 永远不再选择它
                if child.is_fully_expanded() and not child.children:
                    return -float('inf')
                # 防止除以0
                if child.visits == 0:
                    return float('inf')
                return (child.value / child.visits) + self.c * math.sqrt(math.log(node.visits) / child.visits)
            
            # 过滤掉已经是死胡同的子节点
            valid_children = [c for c in node.children if ucb_score(c) != -float('inf')]
            if not valid_children:
                return node  # 所有子路都是死胡同, 自身也变成死胡同
            
            node = max(valid_children, key=ucb_score)
        return node
    
    def _expand(self, node):
        if not node.untried_moves:
            return node
        
        # 随机选择一个未尝试的neighbor进行扩展
        move = random.choice(node.untried_moves)
        node.untried_moves.remove(move)

        child_node = MCTSNode(state=move, parent=node)
        node.children.append(child_node)
        return child_node
    
    def _simulate(self, node):
        current_state = node.state
        depth = 0

        visited = node.get_ancestors_states()
        initial_dist = self.env.heuristic(current_state)

        while current_state != self.env.goal and depth < self.max_rollout_depth:
            neighbors = self.env.get_neighbors(current_state)
            unvisited_neighbors = [n for n in neighbors if n not in visited]

            if not unvisited_neighbors:
                break  # 死胡同

            epsilon = 0.7
            if random.random() < epsilon:
                # 贪心选择距离终点最近的邻居
                current_state = min(unvisited_neighbors, key=lambda n: self.env.heuristic(n))
            else:
                # 随机选择
                current_state = random.choice(unvisited_neighbors)
            visited.add(current_state)
            depth += 1

        final_dist = self.env.heuristic(current_state)
        if final_dist == 0:
            return 10.0  # 找到终点给最大奖励
        else:
            progress = max(0.0, (initial_dist - final_dist) / (initial_dist + 0.001))
            return progress * 0.5
        
    def _backpropagate(self, node, reward):
        while node is not None:
            node.visits += 1
            node.value += reward
            node = node.parent

    def _extract_path(self):
        path = []
        current = self.root
        while current:
            path.append(current.state)
            if current.is_terminal(self.env):
                break
            # 提取路径时, 选择访问次数最多(最可靠)的节点
            valid_children = [c for c in current.children if c.visits > 0]
            if not valid_children:
                break
            current = max(current.children, key=lambda c: c.visits)
        return path
    
# ==========================================
# 4. 可视化
# ==========================================
def draw_map(env, ax, title=""):
    cmap = mcolors.ListedColormap(['white', 'black'])
    ax.imshow(env.grid, cmap=cmap, origin='upper')
    ax.plot(env.start[0], env.start[1], 'go', markersize=10, label="Start")
    ax.plot(env.goal[0], env.goal[1], 'ro', markersize=10, label="Goal")
    ax.set_title(title)
    ax.grid(True, color='gray', linewidth=0.5)

def draw_mcts_tree(ax, node, env):
    # 递归绘制MCTS树枝干
    for child in node.children:
        # 线条粗细与访问次数成正比
        linewidth = min(5, max(0.5, child.visits / 100))
        # 线条颜色透明度与价值成正比
        alpha = min(1.0, max(0.1, (child.value/child.visits if child.visits>0 else 0)))

        ax.plot([node.state[0], child.state[0]], [node.state[1], child.state[1]], color='blue', linewidth=linewidth, 
                alpha=alpha)
        draw_mcts_tree(ax, child, env)

def run_experiment(width, height, density):
    print(f"\n[{width}x{height}]地图实验开始(障碍物密度: {density*100}%)")
    env = GridMap(width, height, density)

    # 1. 测试Dijkstra
    print("正在运行Dijkstra...")
    path_dij, nodes_dij, time_dij = astar_or_dijkstra(env, use_heuristic=False)

    # 2. 测试A*
    print("正在运行A*...")
    path_astar, nodes_astar, time_astar = astar_or_dijkstra(env, use_heuristic=True)

    # 3. 测试MCTS
    print("正在运行MCTS(迭代10000次)...")
    mcts = MCTS(env, iterations=10000, max_rollout_depth=150, exploration_weight=1.5)

    fig, ax = plt.subplots(figsize=(8, 8))
    plt.ion()

    def mcts_vis_callback(root_node, iteration):
        ax.clear()
        draw_map(env, ax, f"MCTS Tree Growth (Iteration: {iteration})")
        draw_mcts_tree(ax, root_node, env)
        plt.pause(0.01)

    path_mcts, nodes_mcts, time_mcts = mcts.search(enable_vis=True, vis_func=mcts_vis_callback)
    plt.ioff()

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    draw_map(env, axes[0], f"A* Path (Len: {len(path_astar) if path_astar else 'None'})")
    if path_astar:
        px, py = zip(*path_astar)
        axes[0].plot(px, py, 'b-', linewidth=2)

    draw_map(env, axes[1], "MTCS Search Tree Structure")
    draw_mcts_tree(axes[1], mcts.root, env)

    draw_map(env, axes[2], f"MCTS Selected Path (Len: {len(path_mcts)})")
    if path_mcts:
        px, py = zip(*path_mcts)
        axes[2].plot(px, py, 'r-', linewidth=3)

    plt.tight_layout()
    plt.show()

    print("-" * 50)
    print(f"{'算法':<10} | {'路径长度':<10} | {'探索节点/迭代':<15} | {'计算时间(s)':<10}")
    print("-" * 50)
    len_dij = len(path_dij) if path_dij else "Failed"
    len_astar = len(path_astar) if path_astar else "Failed"
    len_mcts = len(path_mcts) if path_mcts and path_mcts[-1] == env.goal else "Incomplete"

    print(f"{'Dijkstra':<10} | {str(len_dij):<10} | {nodes_dij:<15} | {time_dij:.4f}")
    print(f"{'A*':<10} | {str(len_astar):<10} | {nodes_astar:<15} | {time_astar:.4f}")
    print(f"{'MCTS':<10} | {str(len_mcts):<10} | {nodes_mcts:<15} | {time_mcts:.4f}")
    print("-" * 50)

if __name__ == "__main__":
    run_experiment(width=50, height=50, density=0.20)