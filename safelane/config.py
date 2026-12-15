"""One place for every setting shared by training and testing."""

LANES, LANE_WIDTH, SPEED_LIMIT = 4, 4.0, 30.0
TRAFFIC = 30                         # other cars
DURATION = 40                        # decisions per episode, one per second
SUBSTEPS, DT = 5, 0.2                # physics steps per decision
TARGET_SPEEDS = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0]      # the agent must be able to slow down with a jam
DENSITY = (1.0, 2.5)                 # drawn once per episode
TRAFFIC_SPEED = (17.0, 26.0)         # each car's preferred speed in m/s
FIRST_GAP = 2.0                      # extra spacing to the first car, so that no episode starts with an unavoidable crash
SIGHT = 100.0                        # the agent sees cars up to 100 m away
ACTIONS = ["LANE_LEFT", "IDLE", "LANE_RIGHT", "FASTER", "SLOWER"]

# An episode succeeds when the agent does not crash and its average speed is at least that of the
# other cars in the same episode. Stopping would avoid crashes, so safety alone does not count.

# Random seeds. Tuning only ever used VALIDATION. TEST was run once, at the end.
VALIDATION_SEED, TEST_SEED = 1_000_000, 2_000_000
