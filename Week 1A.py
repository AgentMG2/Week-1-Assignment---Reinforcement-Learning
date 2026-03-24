# ─────────────────────────────────────────────
#  GridWorld Environment Setup Step 1
# ─────────────────────────────────────────────

# Grid is 5x5. Each cell is a state identified by (row, col).
GRID_SIZE = 5

# Special cell positions
START    = (0, 0)   # Where the agent begins each episode
GOAL     = (4, 4)   # The target the agent must reach
OBSTACLE = (2, 2)   # A cell the agent should avoid

# Rewards
REWARD_GOAL     =  10   # Positive reward for reaching the goal
REWARD_OBSTACLE =  -5   # Penalty for stepping into the obstacle
REWARD_STEP     =  -1   # Small penalty for every normal move (encourages efficiency)

# Actions the agent can take, mapped to (row change, col change)
ACTIONS = {
    0: (-1,  0),   # Up
    1: ( 1,  0),   # Down
    2: ( 0, -1),   # Left
    3: ( 0,  1),   # Right
}
NUM_ACTIONS = len(ACTIONS)


class GridWorld:
    """A simple 5x5 grid environment for reinforcement learning."""

    def reset(self):
        """Put the agent back at the start. Called at the beginning of each episode."""
        self.state = START
        return self.state

    def step(self, action):
        """
        Move the agent according to the chosen action.
        Returns:
            next_state  - the cell the agent moved to
            reward      - the reward received for this move
            done        - True if the episode is over (goal or obstacle reached)
        """
        row, col = self.state
        d_row, d_col = ACTIONS[action]

        # Calculate the new position
        new_row = row + d_row
        new_col = col + d_col

        # If the move goes outside the grid, stay in place
        if not (0 <= new_row < GRID_SIZE and 0 <= new_col < GRID_SIZE):
            new_row, new_col = row, col

        self.state = (new_row, new_col)

        # Determine the reward and whether the episode ends
        if self.state == GOAL:
            return self.state, REWARD_GOAL, True       # Reached the goal — episode ends

        if self.state == OBSTACLE:
            return self.state, REWARD_OBSTACLE, True   # Hit the obstacle — episode ends

        return self.state, REWARD_STEP, False           # Normal move — episode continues


# ─────────────────────────────────────────────
#  Q-Learning Implementation  Step 2
# ─────────────────────────────────────────────
import numpy as np
import random

# Q-table: one row/col pair per state, one value per action.
# Shape is (5, 5, 4) → 5 rows, 5 cols, 4 possible actions.
# All values start at 0 — the agent knows nothing yet.
Q_table = np.zeros((GRID_SIZE, GRID_SIZE, NUM_ACTIONS))

# ── Hyperparameters ──────────────────────────
EPISODES      = 500    # How many full runs (start → goal/obstacle) the agent trains on
ALPHA         = 0.1    # Learning rate — how much new info overwrites old (0=none, 1=full)
GAMMA         = 0.9    # Discount factor — how much future rewards matter (0=greedy, 1=far-sighted)
EPSILON       = 0.1    # Exploration rate — 10% chance of picking a random action instead of the best known one

# ── Training Loop ────────────────────────────
env = GridWorld()

# Keep track of total reward per episode so we can plot learning progress later
rewards_per_episode = []

for episode in range(EPISODES):
    state = env.reset()       # Start fresh at the beginning of each episode
    total_reward = 0

    while True:
        row, col = state

        # ε-greedy action selection:
        # With probability EPSILON → explore (random action)
        # Otherwise             → exploit (pick the best known action from Q-table)
        if random.uniform(0, 1) < EPSILON:
            action = random.randint(0, NUM_ACTIONS - 1)   # Random action (explore)
        else:
            action = np.argmax(Q_table[row, col])          # Best known action (exploit)

        # Take the action, observe the result
        next_state, reward, done = env.step(action)
        next_row, next_col = next_state

        # ── Q-table Update (Bellman equation) ───
        # current Q value for this state-action pair
        current_q = Q_table[row, col, action]

        # The best Q value available from the next state
        best_next_q = np.max(Q_table[next_row, next_col])

        # New Q value = old value + learning_rate * (target - old value)
        # Target = reward received + discounted best future reward
        Q_table[row, col, action] = current_q + ALPHA * (reward + GAMMA * best_next_q - current_q)

        total_reward += reward
        state = next_state

        if done:
            break   # Episode is over — agent reached goal or obstacle

    rewards_per_episode.append(total_reward)

print("Training complete!")
print(f"Average reward over all episodes: {sum(rewards_per_episode) / EPISODES:.2f}")


# ─────────────────────────────────────────────
#  Visualization & Evaluation  Step 3
# ─────────────────────────────────────────────
import matplotlib.pyplot as plt

# ── Plot 1: Reward per Episode ───────────────
# Shows how total reward changes over training.
# A rising trend means the agent is learning — getting more reward with less steps.
plt.figure(figsize=(8, 4))
plt.plot(rewards_per_episode)
plt.title("Total Reward per Episode")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.tight_layout()
plt.savefig("rewards_plot.png")   # Save to file instead of blocking
plt.close()

# ── Plot 2: Q-table Heatmap ──────────────────
# For each cell, take the highest Q-value across all 4 actions.
# Brighter color = the agent has learned that this cell leads toward the goal.
plt.figure(figsize=(5, 5))
plt.imshow(Q_table.max(axis=2), cmap="coolwarm")
plt.colorbar(label="Max Q-value")
plt.title("Q-table Heatmap (Best Action Value per Cell)")
plt.xlabel("Column")
plt.ylabel("Row")
plt.tight_layout()
plt.savefig("qtable_heatmap.png")   # Save to file instead of blocking
plt.close()


# ── Evaluation: test from multiple start positions ───
# After training, we run the agent in pure exploit mode (no random actions).
# We try different starting positions to see if the agent generalizes.
# MAX_STEPS prevents the agent from looping forever if it gets stuck.

ACTION_NAMES = {0: "Up", 1: "Down", 2: "Left", 3: "Right"}
MAX_STEPS = 50   # Safety limit — stop the run if the agent hasn't reached the goal

test_starts = [(0, 0), (0, 4), (4, 0), (1, 3)]   # A variety of starting positions

print("\n── Evaluation ──────────────────────────────")

for start in test_starts:
    env.state = start   # Manually set the start position
    state = start
    steps = 0
    reached_goal = False

    while steps < MAX_STEPS:
        row, col = state

        # Pure exploitation — always pick the best known action, no random exploration
        action = np.argmax(Q_table[row, col])
        state, reward, done = env.step(action)
        steps += 1

        if done:
            reached_goal = (state == GOAL)
            break

    # Report the result for this starting position
    result = f"reached goal in {steps} steps" if reached_goal else "did NOT reach goal"
    print(f"Start {start} → {result}")


# ─────────────────────────────────────────────
#  Testing  Step 4
# ─────────────────────────────────────────────

# ── Test 1: Goal achievement across many runs ─
# Run the agent 10 times from the default start and count how often it reaches the goal.
# A well-trained agent should succeed consistently.
print("\n── Test 1: Goal Achievement ─────────────────")

successes = 0
NUM_TESTS = 10

for _ in range(NUM_TESTS):
    env.state = START
    state = START
    steps = 0

    while steps < MAX_STEPS:
        row, col = state
        action = np.argmax(Q_table[row, col])   # Always exploit — no random moves
        state, reward, done = env.step(action)
        steps += 1

        if done:
            if state == GOAL:
                successes += 1
            break

print(f"Goal reached {successes}/{NUM_TESTS} times from start {START}")


# ── Test 2: Obstacle avoidance check ─────────
# Run a single full episode and log every cell visited.
# The obstacle cell should never appear in the path if the agent learned correctly.
print("\n── Test 2: Obstacle Avoidance ───────────────")

env.state = START
state = START
path = [state]   # Record every cell the agent visits

for _ in range(MAX_STEPS):
    row, col = state
    action = np.argmax(Q_table[row, col])
    state, reward, done = env.step(action)
    path.append(state)
    if done:
        break

# Check whether the obstacle appears anywhere in the recorded path
if OBSTACLE in path:
    print(f"Agent hit the obstacle at {OBSTACLE}!")
else:
    print(f"Agent avoided the obstacle. Path taken: {path}")


# ── Test 3: Q-table convergence check ────────
# A fully converged Q-table would have all positive values because the agent
# has learned that every state eventually leads to a reward.
# In practice, states far from the goal may stay near 0, so we also check
# whether the cells on the known optimal path have positive Q-values.
print("\n── Test 3: Q-table Convergence ──────────────")

if np.all(Q_table > 0):
    print("Full convergence achieved — all Q-values are positive.")
else:
    # Count how many state-action pairs have been updated away from 0
    updated = np.sum(Q_table != 0)
    total   = Q_table.size
    print(f"Partial convergence: {updated}/{total} Q-values have been updated.")

# Check action consistency — the best action at each cell should be stable.
# We record the greedy action for every cell and print it as a policy grid.
print("\nLearned policy (best action per cell):")
action_symbols = {0: "↑", 1: "↓", 2: "←", 3: "→"}

for row in range(GRID_SIZE):
    row_display = ""
    for col in range(GRID_SIZE):
        if (row, col) == GOAL:
            row_display += " G "    # Goal cell
        elif (row, col) == OBSTACLE:
            row_display += " X "    # Obstacle cell
        else:
            best_action = np.argmax(Q_table[row, col])
            row_display += f" {action_symbols[best_action]} "
    print(row_display)
#____________________________________________________________________
#Live Action of the Code

import time

# Make sure your environment and Q_table are already defined and trained
# Example: env = GridWorld() and Q_table has been trained

MAX_STEPS = 50 # safety limit

# Choose a starting position (can be START or any test start)
state = START
env.state = START

print("\nAgent is starting the run!\n")

for step in range(MAX_STEPS):
    row, col = state
    action = np.argmax(Q_table[row, col])  # pick the best move
    state, reward, done = env.step(action)  # move agent

    # Print the current grid
    for r in range(GRID_SIZE):
        row_display = ""
        for c in range(GRID_SIZE):
            if (r, c) == state:
                row_display += " 🤖 "  # agent
            elif (r, c) == GOAL:
                row_display += " ⭐ "  # goal
            elif (r, c) == OBSTACLE:
                row_display += " 🚫 "  # obstacle
            else:
                row_display += " ⬜ "  # empty space
        print(row_display)
    print("\n")

    time.sleep(0.5)  # pause so you can see the moves

    if done:
        if state == GOAL:
            print(f"🎉 Agent reached the goal in {step + 1} steps!")
        else:
            print(f"💥 Agent hit the obstacle at {state}!")
        break
else:
    print("⚠️ Agent did not reach the goal within the step limit.")

