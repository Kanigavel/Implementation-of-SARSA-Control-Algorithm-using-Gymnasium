# Implementation-of-SARSA-Control-Algorithm-using-Gymnasium

## Aim

To implement the **SARSA control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an action-value function that helps the agent select better actions for reaching the goal state while avoiding holes.

---

## Problem Statement
Implement the SARSA control algorithm using the Gymnasium FrozenLake-v1 environment. The objective is to learn an optimal action-value function (Q-table) that enables the agent to reach the goal while avoiding the holes in the environment. The agent uses an epsilon-greedy policy to balance exploration and exploitation during training.


## Software Requirements

Python 3.x
Gymnasium
NumPy
Matplotlib
Google Colab 

## Environment Description

The project uses the FrozenLake-v1 environment from Gymnasium. It is a grid-based environment in which the agent must move from the starting state to the goal while avoiding holes.

The environment contains 16 states (4 × 4 grid) and 4 possible actions:

0 – Left
1 – Down
2 – Right
3 – Up
The agent receives a reward when it successfully reaches the goal. SARSA learns the Q-values through repeated interaction with the environment using an epsilon-greedy policy.

## Theory

SARSA stands for:

$$
S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1}
$$

It updates the Q-value using the action actually selected in the next state.

The SARSA update rule is:

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha
\left[
R_{t+1} + \gamma Q(S_{t+1},A_{t+1}) - Q(S_t,A_t)
\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $S_t$ | Current state |
| $A_t$ | Current action |
| $R_{t+1}$ | Reward received after taking action $A_t$ |
| $S_{t+1}$ | Next state |
| $A_{t+1}$ | Next action selected using the current policy |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |
| $Q(s,a)$ | Action-value function |

---

## Epsilon-Greedy Policy

SARSA uses an epsilon-greedy policy for action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1-\epsilon$, the agent exploits by selecting the action with the highest Q-value.

$$
a =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon \\
\arg\max_a Q(s,a), & \text{with probability } 1-\epsilon
\end{cases}
$$

---


## Algorithm
Import Gymnasium, NumPy and Matplotlib libraries and initialize the FrozenLake environment.



Define the number of states, actions, episodes, learning rate, discount factor and exploration rate.



Initialize the Q-table with zeros and select actions using the epsilon-greedy policy.



Perform the selected action and observe the next state, reward and termination status.



Calculate the TD target and update the Q-value using the SARSA update rule.



Repeat the process for all episodes while gradually reducing epsilon and store the rewards.



Display the final Q-table, state-value function, learned policy, average reward and SARSA learning curve.

## Python Program

```python
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

env = gym.make("FrozenLake-v1", is_slippery=False)

num_states = env.observation_space.n
num_actions = env.action_space.n

print("Kanigavel M ")
print("212224240070")


print("Number of states:", num_states)
print("Number of actions:", num_actions)

num_episodes = 10000
max_steps_per_episode = 100
alpha = 0.1
gamma = 0.99
epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.9995

q_table = np.zeros((num_states, num_actions))

def epsilon_greedy_action(state, epsilon):
    if np.random.random() < epsilon:
        return env.action_space.sample()
    return int(np.argmax(q_table[state]))

rewards_all_episodes = []

for episode in range(num_episodes):
    state, info = env.reset()
    action = epsilon_greedy_action(state, epsilon)
    total_reward = 0

    for step in range(max_steps_per_episode):
        next_state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if terminated or truncated:
            q_table[state, action] += alpha * (reward - q_table[state, action])
            break

        next_action = epsilon_greedy_action(next_state, epsilon)
        td_target = reward + gamma * q_table[next_state, next_action]
        td_error = td_target - q_table[state, action]
        q_table[state, action] += alpha * td_error

        state = next_state
        action = next_action

    epsilon = max(epsilon_min, epsilon * epsilon_decay)
    rewards_all_episodes.append(total_reward)

print("Training completed.")
def print_value_function(values):
    for row in range(4):
        print(" ".join(f"{values[row * 4 + col]:.2f}" for col in range(4)))

def print_policy(policy):
    action_symbols = {0: "L", 1: "D", 2: "R", 3: "U"}
    for row in range(4):
        print(" ".join(action_symbols[a] for a in policy[row * 4:(row + 1) * 4]))

state_values = np.max(q_table, axis=1)
policy = np.argmax(q_table, axis=1)

print("Final Q-table:")
print(q_table)

print("\nState Value Function:")
print_value_function(state_values)

print("\nLearned Policy:")
print_policy(policy)

print("\nAverage reward over last 1000 episodes:", np.mean(rewards_all_episodes[-1000:]))
window = 500

moving_average = np.convolve(
    rewards_all_episodes,
    np.ones(window) / window,
    mode="valid"
)

print("Kanigavel M ")
print("212224240070")
plt.figure(figsize=(10, 5))
plt.plot(moving_average)
plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.title("SARSA Learning Curve")
plt.grid(True)
plt.show()

env.close()



```
---

## Output

```text
Kanigavel M 
212224240070
Number of states: 16
Number of actions: 4
Training completed.
Final Q-table:
[[0.80097357 0.91828379 0.80009563 0.80020552]
 [0.80827466 0.         0.7990373  0.79895999]
 [0.79617834 0.76260161 0.72203578 0.76508107]
 [0.83984657 0.         0.25940567 0.20083287]
 [0.72691658 0.95071295 0.         0.79485624]
 [0.         0.         0.         0.        ]
 [0.         0.9710331  0.         0.77261958]
 [0.         0.         0.         0.        ]
 [0.80211578 0.         0.96615478 0.83557397]
 [0.83175774 0.97671962 0.88880812 0.        ]
 [0.95325497 0.98917813 0.         0.95748302]
 [0.         0.         0.         0.        ]
 [0.         0.         0.         0.        ]
 [0.         0.97205735 0.98997693 0.92032234]
 [0.9175385  0.98979264 1.         0.92614851]
 [0.         0.         0.         0.        ]]

State Value Function:
0.92 0.81 0.80 0.84
0.95 0.00 0.97 0.00
0.97 0.98 0.99 0.00
0.00 0.99 1.00 0.00

Learned Policy:
D L L L
D L D L
R D D L
L R R L

Average reward over last 1000 episodes: 0.938
Kanigavel M 
212224240070


```
<img width="1154" height="554" alt="image" src="https://github.com/user-attachments/assets/007f9589-1ab0-49e8-8955-2544bb61631e" />

---

## Result


The SARSA control algorithm was successfully implemented using the Gymnasium FrozenLake-v1 environment. The agent learned the Q-values through repeated interactions and developed a policy to reach the goal while avoiding holes. The learning performance was evaluated using the average reward and learning curve.



---

## Inference



SARSA learns an action-value function using the current policy.



The epsilon-greedy strategy balances exploration and exploitation.



The Q-table represents the expected future rewards for each state-action pair.



The TD error helps the agent improve its action-value estimates.



The state-value function identifies the maximum expected value of each state.



The learned policy helps the agent select suitable actions to reach the goal.



The learning curve illustrates how the agent's performance improves through training.


