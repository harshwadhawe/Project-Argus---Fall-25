"""
Centralized Reward Constants

Following the Reward Design Framework principles:
- Primary rewards (rescue) should be 10x larger than secondary rewards
- Dense rewards should be 20-50x smaller than sparse rewards
- All rewards should be bounded/clipped
"""

# ============================================================================
# COORDINATED ENVIRONMENT REWARDS
# ============================================================================
COORDINATED_RESCUE_REWARD_ASSIGNED = 100.0  # Primary: rescuing assigned survivor (increased to dominate)
COORDINATED_RESCUE_REWARD_UNASSIGNED = 60.0  # Primary: rescuing unassigned survivor
COORDINATED_DISTANCE_MULTIPLIER = 0.2  # Dense: per step closer (increased to encourage progress)
COORDINATED_PROGRESS_BONUS = 0.5  # Bonus for making significant progress (2+ steps closer)
COORDINATED_COORDINATION_BONUS = 0.1  # Dense: following assignment (increased to encourage coordination)
COORDINATED_MOVE_AWAY_REWARD = 0.0  # Dense: moving away (removed - was exploitable)
COORDINATED_TIME_PENALTY_NEAR = -0.3  # Penalty: when near survivors (reduced - let progress rewards work)
COORDINATED_TIME_PENALTY_BASE = -0.01  # Penalty: base step penalty (reduced - let progress rewards work)
COORDINATED_HOVERING_PENALTY_DIST_0 = [-5.0, -10.0, -20.0]  # Escalating penalties (stronger)
COORDINATED_HOVERING_PENALTY_DIST_1 = [-3.0, -7.0, -15.0]  # Escalating penalties (stronger)
COORDINATED_MAX_REWARD_PER_STEP_NO_RESCUE = 2.0  # Cap: max reward without rescue (increased to allow progress bonuses)
COORDINATED_NO_RESCUE_PENALTY = -0.05  # Constant penalty per step if no rescue after 20 steps (reduced from -0.1)
COORDINATED_REVISIT_PENALTY = -0.2  # Penalty for revisiting same cell (prevents loops and idle behavior)
COORDINATED_IDLE_PENALTY = -0.3  # Additional penalty for staying idle (position doesn't change)
COORDINATED_RECENT_VISIT_PENALTY = -0.1  # Penalty for revisiting recently visited cell (prevents short loops)
COORDINATED_RECENT_VISIT_MEMORY = 3  # Remember last N positions to prevent short loops

# ============================================================================
# SIMPLE ENVIRONMENT REWARDS
# ============================================================================
SIMPLE_RESCUE_REWARD = 20.0  # Primary: rescuing survivor
SIMPLE_DISTANCE_MULTIPLIER = 0.1  # Dense: per step closer
SIMPLE_TIME_PENALTY = -0.01  # Penalty: base step penalty

# ============================================================================
# ENERGY ENVIRONMENT REWARDS
# ============================================================================
ENERGY_DISCOVERY_REWARD = 25.0  # Primary: discovering survivor
ENERGY_DISCOVERY_ASSIGNED_BONUS = 10.0  # Primary: discovering assigned survivor
ENERGY_REPORTING_REWARD_BASE = 15.0  # Primary: reporting discoveries
ENERGY_REPORTING_REWARD_PER_SURVIVOR = 5.0  # Primary: per survivor reported
ENERGY_DISTANCE_MULTIPLIER_ASSIGNED = 0.15  # Dense: per step closer to assigned
ENERGY_DISTANCE_MULTIPLIER_UNASSIGNED = 0.1  # Dense: per step closer to unassigned
ENERGY_EFFICIENCY_BONUS_MAX = 0.5  # Dense: energy efficiency bonus
ENERGY_CHARGING_REWARD_MAX = 1.0  # Dense: strategic charging reward
ENERGY_TIME_PENALTY = -0.005  # Penalty: base step penalty
ENERGY_TIME_PENALTY_NEAR = -0.05  # Penalty: when near survivors

# ============================================================================
# LANDSCAPE ENVIRONMENT REWARDS
# ============================================================================
LANDSCAPE_DISCOVERY_REWARD = 15.0  # Primary: discovering survivor
LANDSCAPE_REPORTING_REWARD_BASE = 10.0  # Primary: reporting discoveries
LANDSCAPE_REPORTING_REWARD_PER_SURVIVOR = 3.0  # Primary: per survivor reported
LANDSCAPE_DISTANCE_MULTIPLIER = 0.3  # Dense: per step closer
LANDSCAPE_PROGRESS_BONUS = 0.2  # Dense: progress bonus
LANDSCAPE_RETURN_BONUS = 0.3  # Dense: returning to base with discoveries
LANDSCAPE_BATTERY_PENALTY = -0.5  # Penalty: low battery
LANDSCAPE_CHARGING_REWARD = 0.2  # Dense: charging when needed
LANDSCAPE_TIME_PENALTY = -0.005  # Penalty: base step penalty

# ============================================================================
# REWARD BOUNDS (for clipping)
# ============================================================================
DISTANCE_REWARD_MIN = -1.0
DISTANCE_REWARD_MAX = 1.0
COORDINATION_BONUS_MIN = 0.0
COORDINATION_BONUS_MAX = 1.0
TIME_PENALTY_MIN = -1.0
TIME_PENALTY_MAX = 0.0
HOVERING_PENALTY_MIN = -10.0
HOVERING_PENALTY_MAX = 0.0

# ============================================================================
# VALIDATION THRESHOLDS
# ============================================================================
MAX_REWARD_WITHOUT_RESCUE = 50.0  # Flag if episode reward > this without rescues
MIN_RESCUE_TO_SECONDARY_RATIO = 10.0  # Rescue reward should be 10x secondary rewards
MAX_REWARD_PER_STEP_NO_RESCUE = 10.0  # Flag if step reward > this without rescue

