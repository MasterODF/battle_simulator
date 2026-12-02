import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation

LENGTH = 100
NUM_A_INIT = 10
NUM_B_INIT = 8
DIST_A_INIT = 10
DIST_B_INIT = 20
SPEED_A = 5
SPEED_B = 8
ALPHA = 0.5            # probability that A wins an encounter
BETA = 1 - ALPHA       # probability that B wins an encounter
T_MAX = 100
DELTA_T = 0.5
NUM_TIME = int(T_MAX / DELTA_T)
SEED = 42
COLLISION_RADIUS = 2   # distance at which an A and a B meet

X, Y, THETA = 0, 1, 2   # names for the last axis


def resolve_collisions(state_a, state_b, alive_a, alive_b, alpha, radius, rng):
    """When a living A and a living B are within `radius`, one dies:
    B with probability alpha, A with probability 1 - alpha (= beta)."""
    diff = state_a[:, None, :2] - state_b[None, :, :2]       # (N_a, N_b, 2)
    dist = np.hypot(diff[..., 0], diff[..., 1])               # (N_a, N_b)
    close = (dist < radius) & alive_a[:, None] & alive_b[None, :]

    for idx_a, idx_b in zip(*np.nonzero(close)):
        # an earlier encounter this step may already have killed one of them
        if not (alive_a[idx_a] and alive_b[idx_b]):
            continue
        if rng.uniform() < alpha:
            alive_b[idx_b] = False
        else:
            alive_a[idx_a] = False


def step(state, speed, dt, length):
    """Advance all particles one time step, bouncing off the walls."""
    new = state.copy()
    x = state[:, X] + speed * dt * np.cos(state[:, THETA])
    y = state[:, Y] + speed * dt * np.sin(state[:, THETA])
    theta = state[:, THETA].copy()

    # Left/right walls: mirror the position, flip the x-component of velocity
    hit_left, hit_right = x < 0, x > length
    x[hit_left] = -x[hit_left]
    x[hit_right] = 2 * length - x[hit_right]
    theta[hit_left | hit_right] = np.pi - theta[hit_left | hit_right]

    # Bottom/top walls: mirror the position, flip the y-component of velocity
    hit_bottom, hit_top = y < 0, y > length
    y[hit_bottom] = -y[hit_bottom]
    y[hit_top] = 2 * length - y[hit_top]
    theta[hit_bottom | hit_top] = -theta[hit_bottom | hit_top]

    new[:, X], new[:, Y], new[:, THETA] = x, y, np.mod(theta, 2 * np.pi)
    return new


def simulate_gas(num_a_init, num_b_init, dist_a_init, dist_b_init,
                 speed_a, speed_b, alpha, beta, num_time, seed):
    rng = np.random.default_rng(seed)

    # time index, particle index, (x, y, theta)
    array_a = np.zeros((num_time, num_a_init, 3))
    array_b = np.zeros((num_time, num_b_init, 3))
    # time index, particle index -> alive?
    alive_a = np.ones((num_time, num_a_init), dtype=bool)
    alive_b = np.ones((num_time, num_b_init), dtype=bool)

    # Gas A: left strip, heading rightwards
    array_a[0, :, X]     = rng.uniform(0, dist_a_init, size=num_a_init)
    array_a[0, :, Y]     = rng.uniform(0, LENGTH, size=num_a_init)
    array_a[0, :, THETA] = rng.uniform(-np.pi / 2, np.pi / 2, size=num_a_init)

    # Gas B: right strip, heading leftwards
    array_b[0, :, X]     = rng.uniform(LENGTH - dist_b_init, LENGTH, size=num_b_init)
    array_b[0, :, Y]     = rng.uniform(0, LENGTH, size=num_b_init)
    array_b[0, :, THETA] = rng.uniform(np.pi / 2, 3 * np.pi / 2, size=num_b_init)

    for t in range(1, num_time):
        # carry everything forward, then move only the living
        alive_a[t] = alive_a[t - 1]
        alive_b[t] = alive_b[t - 1]
        array_a[t] = array_a[t - 1]
        array_b[t] = array_b[t - 1]
        array_a[t, alive_a[t]] = step(array_a[t - 1, alive_a[t]], speed_a, DELTA_T, LENGTH)
        array_b[t, alive_b[t]] = step(array_b[t - 1, alive_b[t]], speed_b, DELTA_T, LENGTH)

        # alive_a[t] and alive_b[t] are views, so this updates them in place
        resolve_collisions(array_a[t], array_b[t], alive_a[t], alive_b[t],
                           alpha, COLLISION_RADIUS, rng)

    return array_a, array_b, alive_a, alive_b


positions_a, positions_b, alive_a, alive_b = simulate_gas(
    NUM_A_INIT, NUM_B_INIT, DIST_A_INIT, DIST_B_INIT,
    SPEED_A, SPEED_B, ALPHA, BETA, NUM_TIME, SEED)


times = np.arange(NUM_TIME) * DELTA_T
num_a = alive_a.sum(axis=1)
num_b = alive_b.sum(axis=1)

fig, (ax, ax_count) = plt.subplots(1, 2, figsize=(12, 5))

# Left: particles in the box
ax.set(xlim=(0, LENGTH), ylim=(0, LENGTH), aspect="equal")
scat_a = ax.scatter(positions_a[0, :, X], positions_a[0, :, Y], c="red", label="A")
scat_b = ax.scatter(positions_b[0, :, X], positions_b[0, :, Y], c="blue", label="B")
ax.legend(loc="upper right")
title = ax.set_title("t = 0")

# Right: number of living particles vs time
ax_count.set(xlim=(0, T_MAX), ylim=(0, max(NUM_A_INIT, NUM_B_INIT) + 1),
             xlabel="time", ylabel="number alive", title="Population")
line_a, = ax_count.step([], [], where="post", color="red", label="A")
line_b, = ax_count.step([], [], where="post", color="blue", label="B")
ax_count.legend(loc="center right")
ax_count.grid(alpha=0.3)

fig.tight_layout()


def update(frame):
    # draw only the living particles
    scat_a.set_offsets(positions_a[frame, alive_a[frame], :2])
    scat_b.set_offsets(positions_b[frame, alive_b[frame], :2])
    title.set_text(f"t = {frame * DELTA_T:g}   A: {num_a[frame]}   B: {num_b[frame]}")

    # grow the population curves up to the current frame
    line_a.set_data(times[:frame + 1], num_a[:frame + 1])
    line_b.set_data(times[:frame + 1], num_b[:frame + 1])
    return scat_a, scat_b, title, line_a, line_b


ani = animation.FuncAnimation(fig=fig, func=update, frames=NUM_TIME, interval=50)
plt.show()