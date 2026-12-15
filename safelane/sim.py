"""A compiled copy of highway-env's driving physics, so that training takes minutes instead of days.

highway-env moves about 35 decisions per second with 30 cars. This version does the same maths on
arrays with numba. `tests/test_sim.py` drives both simulators side by side and checks that every car
ends up in the same place. Final results are always measured in highway-env itself.

Car 0 is the agent. The other cars follow IDM (keep a safe gap) and MOBIL (change lanes when it helps).
State columns are listed in the constants below.
"""

import numpy as np
from numba import njit

from safelane import config as C

X, Y, HEADING, SPEED, TARGET_SPEED, LANE, TARGET_LANE, TIMER, DELTA, STEER, ACCEL = range(11)
COLUMNS = 11
OBSERVATION = 4 + 5 * 5
LANES, WIDTH, LIMIT, DT, SUBSTEPS, SIGHT = C.LANES, C.LANE_WIDTH, C.SPEED_LIMIT, C.DT, C.SUBSTEPS, C.SIGHT
SPEED_LOW, SPEED_STEP, SPEED_COUNT = C.TARGET_SPEEDS[0], C.TARGET_SPEEDS[1] - C.TARGET_SPEEDS[0], len(C.TARGET_SPEEDS)
LENGTH, CAR_WIDTH = 5.0, 2.0
MAX_STEER = np.pi / 3
LEFT, IDLE, RIGHT, FASTER, SLOWER = range(5)


@njit
def not_zero(v):
    if abs(v) > 1e-2:
        return v
    return 1e-2 if v >= 0 else -1e-2


@njit
def clip(v, low, high):
    return max(low, min(high, v))


@njit
def neighbours(s, i, lane):
    """Index of the car ahead of and behind car i in a lane, or -1."""
    front = rear = -1
    for j in range(s.shape[0]):
        if j == i or abs(s[j, Y] - lane * WIDTH) > WIDTH / 2 + 1:
            continue
        if s[i, X] <= s[j, X] and (front < 0 or s[j, X] <= s[front, X]):
            front = j
        if s[j, X] < s[i, X] and (rear < 0 or s[j, X] > s[rear, X]):
            rear = j
    return front, rear


@njit
def wanted_gap(s, i, front):
    c, n = np.cos(s[i, HEADING]), np.sin(s[i, HEADING])
    dvx = s[i, SPEED] * c - s[front, SPEED] * np.cos(s[front, HEADING])
    dvy = s[i, SPEED] * n - s[front, SPEED] * np.sin(s[front, HEADING])
    return 10.0 + s[i, SPEED] * 1.5 + s[i, SPEED] * (dvx * c + dvy * n) / (2 * np.sqrt(15.0))


@njit
def idm(s, i, front, delta):
    """Acceleration that reaches the preferred speed while keeping a safe gap."""
    if i < 0:
        return 0.0
    target = clip(s[i, TARGET_SPEED], 0.0, LIMIT)
    a = 3.0 * (1 - (max(s[i, SPEED], 0.0) / abs(not_zero(target))) ** delta)
    if front >= 0:
        a -= 3.0 * (wanted_gap(s, i, front) / not_zero(s[front, X] - s[i, X])) ** 2
    return a


@njit
def steering(s, i):
    """Steer towards the centre of the target lane."""
    v = not_zero(s[i, SPEED])
    lateral = -(1 / 0.6) * (s[i, Y] - s[i, TARGET_LANE] * WIDTH)
    heading = clip(np.arcsin(clip(lateral / v, -1.0, 1.0)), -np.pi / 4, np.pi / 4)
    rate = (1 / 0.2) * (((heading - s[i, HEADING] + np.pi) % (2 * np.pi)) - np.pi)
    slip = np.arcsin(clip(LENGTH / 2 / v * rate, -1.0, 1.0))
    return clip(np.arctan(2 * np.tan(slip)), -MAX_STEER, MAX_STEER)


@njit
def mobil(s, i, lane):
    """True when changing lane helps car i and does not force the car behind to brake hard."""
    d = s[i, DELTA]
    ahead, behind = neighbours(s, i, lane)
    if idm(s, behind, i, d) < -2.0:
        return False
    old_ahead, _ = neighbours(s, i, int(s[i, LANE]))
    return idm(s, i, ahead, d) - idm(s, i, old_ahead, d) >= 0.2


@njit
def drive_traffic(s, i):
    """One decision of an ordinary car."""
    if s[i, LANE] != s[i, TARGET_LANE]:
        for j in range(s.shape[0]):     # give up the change if another car is already moving into that gap
            if j != i and s[j, LANE] != s[i, TARGET_LANE] and s[j, TARGET_LANE] == s[i, TARGET_LANE]:
                d = s[j, X] - s[i, X]
                if 0 < d < wanted_gap(s, i, j):
                    s[i, TARGET_LANE] = s[i, LANE]
                    break
    elif s[i, TIMER] > 1.0:
        s[i, TIMER] = 0.0
        here = int(s[i, LANE])
        for lane in (here - 1, here + 1):
            if 0 <= lane < LANES and abs(s[i, SPEED]) >= 1 and mobil(s, i, lane):
                s[i, TARGET_LANE] = lane
    s[i, STEER] = steering(s, i)
    front, _ = neighbours(s, i, int(s[i, LANE]))
    a = idm(s, i, front, s[i, DELTA])
    if s[i, LANE] != s[i, TARGET_LANE]:
        front, _ = neighbours(s, i, int(s[i, TARGET_LANE]))
        a = min(a, idm(s, i, front, s[i, DELTA]))
    s[i, ACCEL] = clip(a, -6.0, 6.0)


@njit
def apply_action(s, action):
    if action == LEFT or action == RIGHT:
        lane = clip(s[0, TARGET_LANE] + (1 if action == RIGHT else -1), 0, LANES - 1)
        if abs(s[0, Y] - lane * WIDTH) <= 2 * WIDTH:
            s[0, TARGET_LANE] = lane
    elif action == FASTER or action == SLOWER:
        now = clip(np.round((s[0, SPEED] - SPEED_LOW) / SPEED_STEP), 0, SPEED_COUNT - 1)
        now = clip(now + (1 if action == FASTER else -1), 0, SPEED_COUNT - 1)
        s[0, TARGET_SPEED] = SPEED_LOW + now * SPEED_STEP


@njit
def move(s, i):
    s[i, TIMER] += DT
    beta = np.arctan(0.5 * np.tan(s[i, STEER]))
    s[i, X] += s[i, SPEED] * np.cos(s[i, HEADING] + beta) * DT
    s[i, Y] += s[i, SPEED] * np.sin(s[i, HEADING] + beta) * DT
    s[i, HEADING] += s[i, SPEED] * np.sin(beta) / (LENGTH / 2) * DT
    s[i, SPEED] += s[i, ACCEL] * DT
    best = 0
    for lane in range(1, LANES):
        if abs(s[i, Y] - lane * WIDTH) < abs(s[i, Y] - best * WIDTH):
            best = lane
    s[i, LANE] = best


@njit
def touching(s, j):
    """(overlap now, overlap within the next physics step) for the agent and car j."""
    dx, dy = s[j, X] - s[0, X], s[j, Y] - s[0, Y]
    if np.sqrt(dx * dx + dy * dy) > np.sqrt(LENGTH**2 + CAR_WIDTH**2) + s[0, SPEED] * DT:
        return False, False
    h = (s[0, HEADING], s[j, HEADING])
    rvx = (s[0, SPEED] * np.cos(h[0]) - s[j, SPEED] * np.cos(h[1])) * DT
    rvy = (s[0, SPEED] * np.sin(h[0]) - s[j, SPEED] * np.sin(h[1])) * DT
    now = soon = True
    for k in range(2):
        for quarter in range(2):        # the two face directions of each rectangle
            ax, ay = np.cos(h[k] + quarter * np.pi / 2), np.sin(h[k] + quarter * np.pi / 2)
            reach = 0.0
            for m in range(2):
                reach += LENGTH / 2 * abs(np.cos(h[m]) * ax + np.sin(h[m]) * ay)
                reach += CAR_WIDTH / 2 * abs(-np.sin(h[m]) * ax + np.cos(h[m]) * ay)
            centre, shift = dx * ax + dy * ay, rvx * ax + rvy * ay
            if abs(centre) - reach > 0:
                now = False
            low, high = min(0.0, shift), max(0.0, shift)       # range swept by the agent
            if centre - reach > high or centre + reach < low:
                soon = False
    return now, soon


@njit
def advance(s, action):
    """One decision (1 second). Returns True when the agent crashed."""
    apply_action(s, action)
    crashed = False
    hit_next = s[0, TIMER] < 0          # an overlap predicted at the end of the previous second
    s[0, TIMER] = 0.0
    for _ in range(SUBSTEPS):
        s[0, STEER] = steering(s, 0)
        s[0, ACCEL] = (s[0, TARGET_SPEED] - s[0, SPEED]) / 0.6
        for i in range(1, s.shape[0]):
            drive_traffic(s, i)
        for i in range(s.shape[0]):
            move(s, i)
        if hit_next:
            return True
        for j in range(1, s.shape[0]):
            now, soon = touching(s, j)
            crashed |= now
            hit_next |= soon
        if crashed:
            return True
    s[0, TIMER] = -1.0 if hit_next else 0.0
    return False


@njit
def observe(s, out):
    """What the agent sees: its own motion, then the car ahead and behind in five lanes.

    Own motion is speed, target speed, position within the lane and unfinished lane change. Each lane, from
    two to the left to two to the right, gives: lane exists, gap ahead, closing speed ahead, gap behind,
    closing speed behind. Gaps are bumper to bumper and 1.0 means nothing within 100 m.
    """
    here = int(s[0, LANE])
    out[0], out[1] = s[0, SPEED] / 30, s[0, TARGET_SPEED] / 30
    out[2], out[3] = (s[0, Y] - here * WIDTH) / WIDTH, s[0, TARGET_LANE] - here
    for k in range(5):
        lane, at = here + k - 2, 4 + 5 * k
        out[at:at + 5] = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        if not 0 <= lane < LANES:
            continue
        front, rear = neighbours(s, 0, lane)
        out[at], out[at + 1], out[at + 3] = 1.0, 1.0, 1.0
        if front >= 0 and s[front, X] - s[0, X] - LENGTH < SIGHT:
            out[at + 1] = (s[front, X] - s[0, X] - LENGTH) / SIGHT
            out[at + 2] = (s[0, SPEED] - s[front, SPEED]) / 15
        if rear >= 0 and s[0, X] - s[rear, X] - LENGTH < SIGHT:
            out[at + 3] = (s[0, X] - s[rear, X] - LENGTH) / SIGHT
            out[at + 4] = (s[rear, SPEED] - s[0, SPEED]) / 15


def new_episode(rng: np.random.Generator, density=None) -> np.ndarray:
    """Random traffic ahead of the agent, drawn the way highway-env does it."""
    s = np.zeros((C.TRAFFIC + 1, COLUMNS))
    density = rng.uniform(*C.DENSITY) if density is None else density
    squeeze = np.exp(-5 / 40 * LANES)
    speed = np.concatenate([[25.0], rng.uniform(*C.TRAFFIC_SPEED, C.TRAFFIC)])
    offset = np.concatenate([[1.5, C.FIRST_GAP], np.full(C.TRAFFIC - 1, 1 / density)]) * (12 + speed) * squeeze
    s[:, X] = 3 * offset[0] + np.cumsum(offset * rng.uniform(0.9, 1.1, len(s)))
    s[:, LANE] = s[:, TARGET_LANE] = rng.integers(0, LANES, len(s))
    s[:, Y] = s[:, LANE] * WIDTH
    s[:, SPEED] = s[:, TARGET_SPEED] = speed
    s[:, TIMER] = (s[:, X] + s[:, Y]) * np.pi % 1.0
    s[0, TIMER] = 0.0
    s[:, DELTA] = rng.uniform(3.5, 4.5, len(s))
    return s
