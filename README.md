### Reinforcement Learning using DQN

This repository contains a Jupyter notebook that demonstrates the implementation of a **Deep Q-Network (DQN)** agent to solve the **`Pendulum-v0`** control problem from OpenAI Gym.

---

### Introduction

The project's primary objective is to train a reinforcement learning agent to balance a pendulum. The agent learns to apply the optimal torque at each step to keep the pendulum in an upright position. Unlike standard RL problems with discrete actions, this project handles the continuous action space of the pendulum environment by discretizing the torque values into fixed bins, allowing the use of a value-based method like DQN.

---

### Problem Statement

The goal is to train an agent to keep a pendulum upright by applying the correct torque at each time step. The environment used is `Pendulum-v0` from OpenAI Gym.

The agent receives a negative reward (penalty) at each step, calculated by the formula:
$$r = -\left(\theta^2 + 0.1 \cdot \dot{\theta}^2 + 0.001 \cdot \text{torque}^2\right)$$
where:
* $\\theta$ is the angle from the upright position.
* $\\dot{\\theta}$ is the angular velocity.
* `torque` is the action applied by the agent.

The agent's objective is to minimize this penalty, thereby maximizing its total return (making it less negative) over a 200-step episode.

---

### Solution: Deep Q-Network (DQN)

A **Deep Q-Network (DQN)** is a value-based reinforcement learning algorithm. It uses a neural network to estimate the Q-value for each possible action in a given state. The agent then selects the action with the highest predicted Q-value.

Because the `Pendulum-v0` environment has a continuous torque range (from -2.0 to 2.0), this implementation discretizes the action space into a set of 11 evenly spaced values, allowing the DQN to operate effectively.

---

### Environment: OpenAI Gym and `Pendulum-v0`

* **OpenAI Gym**: A toolkit that provides a standardized API for reinforcement learning tasks, offering a collection of ready-made environments for development and testing.
* **State Space**: The agent's observation is a three-dimensional vector: `[cos(theta), sin(theta), theta_dot]`.
* **Action Space**: The action is a single, continuous value representing the torque, ranging from -2.0 to 2.0. This is discretized to work with DQN.

---

### Code & Libraries

The notebook is implemented in Python and uses the following key libraries:
* **TensorFlow/Keras**: For building the Deep Q-Network neural network.
* **OpenAI Gym**: To provide the simulation environment.
* **NumPy**: For numerical operations and data handling.
* **Matplotlib, Seaborn, Plotly**: For visualization and plotting.

---

### Results

The training logs show the agent's progress in minimizing the negative reward. The total return for an episode (the sum of rewards over 200 steps) gradually becomes less negative as the agent learns to balance the pendulum more effectively. For example, early episodes might show returns around -1000, while later episodes improve to values like -250.
