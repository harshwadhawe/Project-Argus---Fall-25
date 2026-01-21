"""
Drone Force Calculation Module

Calculates forces acting on a drone based on environmental conditions including
wind, temperature, humidity, precipitation, and air pressure. Used for simulating
realistic drone physics in rescue operations.

Physics models:
- Air density: Ideal gas law with humidity correction
- Drag force: Quadratic drag model
- Thrust: Rotor-based thrust calculation
- Precipitation: Simplified mass accumulation effect
"""

import numpy as np
from typing import Dict, Tuple, Optional

# Physical constants
GRAVITY = 9.81  # m/s^2
GAS_CONSTANT = 287.0  # J/(kg·K) for dry air
WATER_VAPOR_MOLAR_MASS_RATIO = 0.378  # M_water / M_air


class BatteryModel:
    """
    Battery model for tracking state of charge, voltage, and energy consumption.
    
    Models battery behavior including:
    - Non-linear discharge characteristics
    - Temperature effects on capacity
    - Voltage curve modeling
    - Charge/discharge efficiency
    """
    
    def __init__(
        self,
        capacity_wh: float = 300.0,  # Battery capacity in Watt-hours
        initial_soc: float = 1.0,  # Initial state of charge (0-1)
        nominal_voltage: float = 11.1,  # Nominal voltage (V)
        temperature: float = 25.0,  # Operating temperature (°C)
        discharge_efficiency: float = 0.95,  # Discharge efficiency (0-1)
        min_voltage: float = 9.0,  # Minimum safe voltage (V)
        max_voltage: float = 12.6  # Maximum voltage (V)
    ):
        """
        Initialize battery model.
        
        Args:
            capacity_wh: Battery capacity in Watt-hours
            initial_soc: Initial state of charge (0-1, where 1.0 = 100%)
            nominal_voltage: Nominal battery voltage in Volts
            temperature: Operating temperature in Celsius
            discharge_efficiency: Efficiency of energy discharge (0-1)
            min_voltage: Minimum safe operating voltage
            max_voltage: Maximum battery voltage
        """
        self.capacity_wh = capacity_wh
        self.nominal_voltage = nominal_voltage
        self.temperature = temperature
        self.discharge_efficiency = discharge_efficiency
        self.min_voltage = min_voltage
        self.max_voltage = max_voltage
        
        # State of charge (0-1)
        self.soc = float(np.clip(initial_soc, 0.0, 1.0))
        
        # Temperature effect on capacity (reduced capacity at low temps)
        self.temp_factor = self._calculate_temp_factor(temperature)
        self.effective_capacity_wh = capacity_wh * self.temp_factor
        
        # Track consumed energy
        self.consumed_energy_wh = 0.0
    
    def _calculate_temp_factor(self, temp: float) -> float:
        """
        Calculate temperature factor affecting battery capacity.
        
        Capacity decreases at low temperatures.
        """
        # Simplified model: capacity drops below 0°C
        if temp < 0:
            return 0.5 + 0.5 * (temp + 20) / 20  # Linear decrease
        elif temp < 20:
            return 0.8 + 0.2 * temp / 20  # Gradual increase
        else:
            return 1.0  # Full capacity at 20°C+
    
    def consume_energy(self, power_watts: float, time_seconds: float) -> float:
        """
        Consume energy from battery.
        
        Args:
            power_watts: Power consumption in Watts
            time_seconds: Time duration in seconds
            
        Returns:
            Actual energy consumed (accounting for efficiency) in Wh
        """
        # Energy consumed = power * time / efficiency
        energy_wh = (power_watts * time_seconds / 3600.0) / self.discharge_efficiency
        
        # Update SOC
        self.consumed_energy_wh += energy_wh
        remaining_energy = self.effective_capacity_wh - self.consumed_energy_wh
        self.soc = max(0.0, remaining_energy / self.effective_capacity_wh)
        
        return energy_wh
    
    def get_soc(self) -> float:
        """Get current state of charge (0-1)."""
        return float(self.soc)
    
    def get_voltage(self) -> float:
        """
        Get current battery voltage based on SOC.
        
        Uses simplified voltage curve: voltage drops non-linearly with SOC.
        """
        # Simplified voltage curve: V = V_min + (V_max - V_min) * SOC^0.5
        # This models the non-linear discharge characteristic
        voltage = self.min_voltage + (self.max_voltage - self.min_voltage) * (self.soc ** 0.5)
        return float(voltage)
    
    def get_remaining_energy_wh(self) -> float:
        """Get remaining energy in Watt-hours."""
        return float(self.effective_capacity_wh * self.soc)
    
    def get_remaining_time(self, power_watts: float) -> float:
        """
        Estimate remaining flight time at given power consumption.
        
        Args:
            power_watts: Current power consumption in Watts
            
        Returns:
            Estimated remaining time in seconds
        """
        if power_watts <= 0:
            return float('inf')
        
        remaining_energy_joules = self.get_remaining_energy_wh() * 3600.0
        time_seconds = (remaining_energy_joules * self.discharge_efficiency) / power_watts
        return float(time_seconds)
    
    def is_low_battery(self, threshold: float = 0.2) -> bool:
        """
        Check if battery is low.
        
        Args:
            threshold: SOC threshold for low battery (default 20%)
            
        Returns:
            True if SOC is below threshold
        """
        return self.soc < threshold
    
    def is_critical_battery(self, threshold: float = 0.05) -> bool:
        """
        Check if battery is critically low (emergency landing required).
        
        Args:
            threshold: SOC threshold for critical battery (default 5%)
            
        Returns:
            True if SOC is below critical threshold
        """
        return self.soc < threshold
    
    def reset(self, initial_soc: float = 1.0):
        """Reset battery to initial state."""
        self.soc = float(np.clip(initial_soc, 0.0, 1.0))
        self.consumed_energy_wh = 0.0


def calculate_drone_forces(
    x: float,
    y: float,
    wind_speed: float,  # m/s
    wind_direction: float,  # radians (0 = east, pi/2 = north)
    temperature: float,  # °C
    humidity: float,  # 0-1 (relative humidity)
    precipitation: float,  # mm/h
    phase: str,  # "rain", "snow", or "none"
    air_pressure: float,  # Pa
    drone_mass: float,  # kg
    rotor_count: int,  # number of rotors
    rotor_diameter: float,  # m
    rotor_speed_rpm: float,  # rev/min
    drone_velocity: Optional[np.ndarray] = None,  # m/s [vx, vy, vz]
    C_T: float = 0.1,  # thrust coefficient (typical range: 0.05-0.15)
    C_D: float = 1.0,  # drag coefficient (typical range: 0.8-1.2)
    drone_area: float = 0.1,  # m^2 frontal area
    include_precipitation: bool = True,
    battery_state: Optional[BatteryModel] = None,  # Battery model for energy tracking
    timestep: float = 1.0  # Time step in seconds for energy consumption
) -> Dict[str, np.ndarray]:
    """
    Calculate all forces acting on a drone in given environmental conditions.
    
    Args:
        x: X position (currently unused, reserved for future spatial effects)
        y: Y position (currently unused, reserved for future spatial effects)
        wind_speed: Wind speed in m/s
        wind_direction: Wind direction in radians (0 = east, pi/2 = north)
        temperature: Air temperature in Celsius
        humidity: Relative humidity (0-1)
        precipitation: Precipitation rate in mm/h
        phase: Precipitation phase ("rain", "snow", or "none")
        air_pressure: Atmospheric pressure in Pascals
        drone_mass: Drone mass in kg
        rotor_count: Number of rotors
        rotor_diameter: Rotor diameter in meters
        rotor_speed_rpm: Rotor speed in revolutions per minute
        drone_velocity: Optional drone velocity vector [vx, vy, vz] in m/s.
                       If None, assumes hover (zero velocity).
        C_T: Thrust coefficient (dimensionless)
        C_D: Drag coefficient (dimensionless)
        drone_area: Frontal area of drone in m^2
        include_precipitation: Whether to include precipitation effects
        
    Returns:
        Dictionary containing:
            - air_density: Air density in kg/m^3
            - F_drag: Drag force vector [Fx, Fy, Fz] in N
            - F_gravity: Gravity force vector [0, 0, -mg] in N
            - F_precip: Precipitation force vector [0, 0, Fz] in N
            - F_thrust: Thrust force vector [0, 0, T] in N
            - F_env: Total environmental force (gravity + drag + precip) in N
            - F_net: Net force on drone (thrust - environmental) in N
            - v_rel: Relative wind velocity vector in m/s
            - can_hover: Boolean indicating if thrust can overcome gravity
            - energy_consumption_wh: Energy consumed this timestep in Wh (if battery_state provided)
            - power_consumption_w: Power consumption in Watts (if battery_state provided)
            - battery_soc: Current battery SOC (if battery_state provided)
            - battery_warning: Low battery warning flag (if battery_state provided)
    """
    # Input validation
    if humidity < 0 or humidity > 1:
        raise ValueError(f"Humidity must be between 0 and 1, got {humidity}")
    if temperature < -50 or temperature > 60:
        raise ValueError(f"Temperature {temperature}°C is outside reasonable range (-50 to 60°C)")
    if wind_speed < 0:
        raise ValueError(f"Wind speed must be non-negative, got {wind_speed}")
    if drone_mass <= 0:
        raise ValueError(f"Drone mass must be positive, got {drone_mass}")
    if rotor_count <= 0:
        raise ValueError(f"Rotor count must be positive, got {rotor_count}")
    
    # 1. Calculate air density using ideal gas law with humidity correction
    T_kelvin = temperature + 273.15
    # Corrected ideal gas law accounting for water vapor
    rho = air_pressure * (1 - WATER_VAPOR_MOLAR_MASS_RATIO * humidity) / (GAS_CONSTANT * T_kelvin)
    
    # 2. Calculate wind vector in 3D space
    # Wind direction: 0 = east (+x), pi/2 = north (+y)
    v_wind = np.array([
        wind_speed * np.cos(wind_direction),
        wind_speed * np.sin(wind_direction),
        0.0  # Assuming horizontal wind only
    ])
    
    # 3. Calculate relative velocity (wind relative to drone)
    if drone_velocity is None:
        # Assume hover condition (zero velocity)
        v_drone = np.array([0.0, 0.0, 0.0])
    else:
        v_drone = np.array(drone_velocity)
    
    v_rel = v_wind - v_drone  # Wind relative to drone
    v_rel_magnitude = np.linalg.norm(v_rel)
    
    # 4. Calculate drag force (quadratic drag model)
    # F_drag = -0.5 * rho * C_D * A * |v_rel| * v_rel
    # Direction: opposite to relative velocity
    if v_rel_magnitude > 1e-6:  # Avoid division by zero
        drag_magnitude = 0.5 * rho * C_D * drone_area * (v_rel_magnitude ** 2)
        F_drag = -drag_magnitude * (v_rel / v_rel_magnitude)
    else:
        F_drag = np.array([0.0, 0.0, 0.0])
    
    # 5. Gravity force (always downward)
    F_gravity = np.array([0.0, 0.0, -drone_mass * GRAVITY])
    
    # 6. Calculate rotor thrust
    # Thrust model: T = C_T * rho * (n^2) * (D^4)
    # where n is rotational speed in rev/s, D is rotor diameter
    n_rev_per_sec = rotor_speed_rpm / 60.0
    T_per_rotor = C_T * rho * (n_rev_per_sec ** 2) * (rotor_diameter ** 4)
    
    # Total thrust (assumes all rotors point upward)
    F_thrust = np.array([0.0, 0.0, rotor_count * T_per_rotor])
    
    # 7. Precipitation effects
    # Simplified model: accumulated mass creates downward force
    if include_precipitation and phase.lower() in ["rain", "snow"]:
        # Rain density ~1000 kg/m^3, snow ~100 kg/m^3
        precip_density = 1000.0 if phase.lower() == "rain" else 100.0  # kg/m^3
        
        # Accumulation rate (very simplified)
        # Assumes precipitation accumulates on drone surface
        accumulation_rate = precipitation / 3600.0  # mm/h to m/s
        accumulated_mass_rate = precip_density * drone_area * accumulation_rate * 0.001  # kg/s
        
        # Force from accumulated mass (downward)
        F_precip = np.array([0.0, 0.0, -accumulated_mass_rate * GRAVITY])
    else:
        F_precip = np.array([0.0, 0.0, 0.0])
    
    # 8. Calculate net forces
    F_env = F_gravity + F_drag + F_precip
    F_net = F_thrust + F_env  # Net force = thrust + environmental forces
    
    # 9. Check if drone can hover (thrust >= gravity)
    thrust_z = F_thrust[2]
    gravity_z = abs(F_gravity[2])
    can_hover = thrust_z >= gravity_z
    
    # 10. Calculate energy consumption if battery state provided
    result = {
        "air_density": rho,
        "F_drag": F_drag,
        "F_gravity": F_gravity,
        "F_precip": F_precip,
        "F_thrust": F_thrust,
        "F_env": F_env,
        "F_net": F_net,
        "v_rel": v_rel,
        "v_rel_magnitude": v_rel_magnitude,
        "can_hover": can_hover,
        "thrust_to_weight_ratio": thrust_z / gravity_z if gravity_z > 0 else float('inf')
    }
    
    # Calculate power and energy consumption if battery model provided
    if battery_state is not None:
        power_info = calculate_power_consumption(
            F_thrust=thrust_z,
            rotor_speed_rpm=rotor_speed_rpm,
            rotor_count=rotor_count,
            rotor_diameter=rotor_diameter,
            air_density=rho,
            efficiency=0.7,
            temperature=temperature
        )
        
        # Consume energy from battery
        energy_consumed = battery_state.consume_energy(
            power_watts=power_info["total_power"],
            time_seconds=timestep
        )
        
        result["energy_consumption_wh"] = energy_consumed
        result["power_consumption_w"] = power_info["total_power"]
        result["battery_soc"] = battery_state.get_soc()
        result["battery_warning"] = battery_state.is_low_battery(threshold=0.2)
        result["battery_critical"] = battery_state.is_critical_battery(threshold=0.05)
        result["power_breakdown"] = power_info
    
    return result


def calculate_power_consumption(
    F_thrust: float,
    rotor_speed_rpm: float,
    rotor_count: int,
    rotor_diameter: float,
    air_density: float,
    efficiency: float = 0.7,
    temperature: float = 25.0
) -> Dict[str, float]:
    """
    Calculate power consumption using blade element momentum theory.
    
    Args:
        F_thrust: Total thrust force in N
        rotor_speed_rpm: Rotor speed in RPM
        rotor_count: Number of rotors
        rotor_diameter: Rotor diameter in meters
        air_density: Air density in kg/m^3
        efficiency: Motor efficiency (0-1)
        temperature: Air temperature in Celsius (affects motor efficiency)
        
    Returns:
        Dictionary containing:
            - total_power: Total power consumption in Watts
            - induced_power: Power for induced velocity in Watts
            - profile_power: Profile power (blade drag) in Watts
            - power_per_rotor: Power per rotor in Watts
    """
    rotor_speed_rps = rotor_speed_rpm / 60.0
    F_per_rotor = F_thrust / rotor_count
    rotor_area = np.pi * (rotor_diameter / 2.0) ** 2
    
    # Induced velocity (momentum theory)
    # v_i = sqrt(T / (2 * rho * A))
    if air_density > 0 and rotor_area > 0:
        induced_velocity = np.sqrt(F_per_rotor / (2.0 * air_density * rotor_area))
    else:
        induced_velocity = 0.0
    
    # Induced power: P_i = T * v_i
    induced_power_per_rotor = F_per_rotor * induced_velocity
    
    # Profile power (simplified): P_p = C_p * rho * A * (omega * R)^3
    # Using simplified coefficient
    C_p = 0.01  # Profile power coefficient
    tip_speed = rotor_speed_rps * 2 * np.pi * (rotor_diameter / 2.0)
    profile_power_per_rotor = C_p * air_density * rotor_area * (tip_speed ** 3)
    
    # Total power per rotor
    power_per_rotor = (induced_power_per_rotor + profile_power_per_rotor)
    
    # Temperature effect on motor efficiency (reduced at high temps)
    temp_efficiency_factor = 1.0
    if temperature > 40:
        temp_efficiency_factor = 1.0 - 0.01 * (temperature - 40)  # 1% loss per °C above 40°C
    elif temperature < 0:
        temp_efficiency_factor = 0.9  # Reduced efficiency in cold
    
    effective_efficiency = efficiency * temp_efficiency_factor
    
    # Total power accounting for efficiency
    total_power = (power_per_rotor * rotor_count) / effective_efficiency
    
    return {
        "total_power": float(total_power),
        "induced_power": float(induced_power_per_rotor * rotor_count),
        "profile_power": float(profile_power_per_rotor * rotor_count),
        "power_per_rotor": float(power_per_rotor),
        "induced_velocity": float(induced_velocity)
    }


if __name__ == "__main__":
    # Example usage
    print("=" * 60)
    print("Drone Force Calculation Example")
    print("=" * 60)
    
    # Example 1: Hover condition with wind
    forces = calculate_drone_forces(
        x=0,
        y=0,
        wind_speed=5.0,  # 5 m/s wind
        wind_direction=np.pi / 4,  # 45 degrees (northeast)
        temperature=20.0,  # 20°C
        humidity=0.5,  # 50% humidity
        precipitation=2.0,  # 2 mm/h light rain
        phase="rain",
        air_pressure=101325.0,  # Standard atmospheric pressure
        drone_mass=1.5,  # 1.5 kg drone
        rotor_count=4,
        rotor_diameter=0.3,  # 30 cm rotors
        rotor_speed_rpm=5000
    )
    
    print("\n📊 Force Analysis:")
    print(f"  Air Density: {forces['air_density']:.3f} kg/m³")
    print(f"  Drag Force: {forces['F_drag']} N")
    print(f"  Gravity Force: {forces['F_gravity']} N")
    print(f"  Thrust Force: {forces['F_thrust']} N")
    print(f"  Net Force: {forces['F_net']} N")
    print(f"  Can Hover: {'✅ Yes' if forces['can_hover'] else '❌ No'}")
    print(f"  Thrust/Weight Ratio: {forces['thrust_to_weight_ratio']:.2f}")
    
    # Example 2: High wind condition
    print("\n" + "=" * 60)
    print("High Wind Condition (15 m/s)")
    print("=" * 60)
    
    forces_high_wind = calculate_drone_forces(
        x=0, y=0,
        wind_speed=15.0,
        wind_direction=0.0,  # East
        temperature=15.0,
        humidity=0.6,
        precipitation=0.0,
        phase="none",
        air_pressure=101325.0,
        drone_mass=1.5,
        rotor_count=4,
        rotor_diameter=0.3,
        rotor_speed_rpm=6000  # Higher RPM to compensate
    )
    
    print(f"  Drag Force: {forces_high_wind['F_drag']} N")
    print(f"  Net Force: {forces_high_wind['F_net']} N")
    print(f"  Can Hover: {'✅ Yes' if forces_high_wind['can_hover'] else '❌ No'}")
    print(f"  Thrust/Weight Ratio: {forces_high_wind['thrust_to_weight_ratio']:.2f}")
