# Claude Code Conversation Log
## Assignment: Q-Learning GridWorld — Week 1A
---

### Prompt 1
**User:** You don't have to write or run any code, but I first want to let you know what my assignment is:
Objective: Develop a reinforcement learning agent using the Q-learning algorithm to navigate a simplified 5x5 GridWorld environment. Understand how the agent learns optimal policies to reach a specified goal while avoiding an obstacle.

**Claude:** Got it. A 5x5 GridWorld with Q-learning — single goal, single obstacle, with learning visualization. Classic setup for understanding the fundamentals of tabular RL. Whenever you're ready to start implementing or have questions about any part of the assignment — the environment setup, Q-learning algorithm, hyperparameter choices, or visualization — just let me know.

---

### Prompt 2
**User:** Can you explain to me in simple terms what this assignment is all about?

**Claude:** Explained the assignment in plain terms:
- The environment is a 5x5 grid with a Start, Goal, and Obstacle cell.
- The agent moves up/down/left/right and learns by trial and error.
- Q-Learning tracks which moves are good or bad in a Q-table.
- Over many episodes the agent finds the optimal path.
- The deliverables are: the grid environment, Q-learning agent, training loop, and visualization.

---

### Prompt 3 — Step 1: Environment Setup
**User:** Let's start coding. Create a 5x5 grid where each cell represents a unique state. Define state transitions based on the agent's actions (up, down, left, right). Establish reward values for goal, obstacle, and standard movements to guide the learning process. Keep it simple and add comments.

**Claude:** Wrote the GridWorld environment class with:
- `GRID_SIZE = 5`, `START`, `GOAL`, `OBSTACLE` constants
- `REWARD_GOAL = 10`, `REWARD_OBSTACLE = -5`, `REWARD_STEP = -1`
- `ACTIONS` dictionary mapping action IDs to (row, col) deltas
- `GridWorld` class with `reset()` and `step()` methods
- Boundary checking to keep the agent inside the grid
- Episode termination on goal or obstacle

---

### Prompt 4 — Step 2: Q-Learning Implementation
**User:** Same thing here for step 2, keep it simple and add comments: Q-learning implementation with zeros for all state-action pairs. Train the agent over a defined number of episodes. Use an ε-greedy strategy to balance exploration and exploitation.

**Claude:** Added Q-learning on top of the environment:
- `Q_table = np.zeros((5, 5, 4))` — starts with no knowledge
- Hyperparameters: `EPISODES=500`, `ALPHA=0.1`, `GAMMA=0.9`, `EPSILON=0.1`
- ε-greedy action selection: 10% random exploration, 90% exploitation
- Bellman equation Q-table update inside the training loop
- `rewards_per_episode` list to track learning progress over time

---

### Prompt 5 — Step 3: Visualization & Evaluation
**User:** Same thing here for step 3, keep it simple and add comments: Track learning progress by visualizing Q-table updates across episodes. Measure the number of steps taken to reach the goal. Evaluate the agent by testing it from different start positions.

**Claude:** Added visualization and evaluation:
- **Plot 1:** Line chart of total reward per episode (learning curve)
- **Plot 2:** Heatmap of the Q-table's max values per cell using `matplotlib`
- **Evaluation loop:** Tested agent from `(0,0)`, `(0,4)`, `(4,0)`, `(1,3)` in pure exploit mode
- Plots saved as `rewards_plot.png` and `qtable_heatmap.png`

---

### Prompt 6 — Step 4: Testing
**User:** Same thing here, keep it simple and add comments: Verify successful goal achievement running the agent multiple times with different starting positions. Ensure the agent avoids obstacles. Validate Q-table updates and check for convergence.

**Claude:** Added three formal tests:
- **Test 1:** Ran agent 10 times from `START`, counted successes (goal reached 10/10)
- **Test 2:** Recorded full path and checked obstacle cell never appeared
- **Test 3:** Checked Q-table convergence (92/100 values updated), printed learned policy grid with arrows (↑↓←→), G for goal, X for obstacle

---

### Prompt 7 — Run the Code
**User:** Now run this code.

**Claude:** Initial run blocked on `plt.show()` (matplotlib waiting for window close).
Stopped the process, changed both `plt.show()` calls to `plt.savefig()` + `plt.close()` to allow the script to run non-interactively.

**Refinement made:**
```python
# Before
plt.show()

# After
plt.savefig("rewards_plot.png")
plt.close()
```

**Final output:**
```
Training complete!
Average reward over all episodes: -0.00

── Evaluation ──────────────────────────────
Start (0, 0) → reached goal in 8 steps
Start (0, 4) → reached goal in 4 steps
Start (4, 0) → reached goal in 4 steps
Start (1, 3) → reached goal in 4 steps

── Test 1: Goal Achievement ─────────────────
Goal reached 10/10 times from start (0, 0)

── Test 2: Obstacle Avoidance ───────────────
Agent avoided the obstacle. Path taken: [(0, 0), (0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (3, 3), (3, 4), (4, 4)]

── Test 3: Q-table Convergence ──────────────
Partial convergence: 92/100 Q-values have been updated.

Learned policy (best action per cell):
 →  →  ↓  ↓  ↓
 →  →  →  ↓  ↓
 →  ↓  X  ↓  ↓
 →  →  →  →  ↓
 →  →  →  →  G
```

---

### Key Design Decisions & Iterations

| Decision | Reason |
|---|---|
| `REWARD_STEP = -1` | Encourages shortest path — without it the agent has no reason to be efficient |
| `EPSILON = 0.1` | 10% exploration keeps learning stable without too much randomness |
| `GAMMA = 0.9` | Agent values future rewards, not just immediate ones |
| `EPISODES = 500` | Enough for convergence on a small 5x5 grid |
| Saved plots to `.png` instead of `plt.show()` | Prevents script from blocking when run non-interactively |
| Evaluation from multiple start positions | Confirms the agent generalized beyond its `(0,0)` training start |
