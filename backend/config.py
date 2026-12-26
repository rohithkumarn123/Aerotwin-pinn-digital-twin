"""Physical and geometric configuration for the AeroTwin 3D Turbine Blade PINN."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BladeConfig:
    # Blade geometry (meters)
    span_length: float = 0.25       # z in [0, 0.25] m (root to tip)
    root_chord: float = 0.12        # chord at root
    tip_chord: float = 0.075        # chord at tip
    thickness_ratio: float = 0.14   # NACA-style symmetric thickness ratio
    twist_deg: float = 28.0         # linear twist root -> tip (degrees)

    # Inconel-718 nickel superalloy material properties
    true_conductivity_k: float = 11.4     # W/(m*K)
    density_rho: float = 8190.0           # kg/m^3
    specific_heat_cp: float = 435.0       # J/(kg*K)
    t_max: float = 10.0                   # 10-second transient window
    t_root_k: float = 650.0               # cooled root temperature [K]
    t_tip_hot_k: float = 1350.0           # hot gas leading-edge / tip [K]
    t_initial_k: float = 700.0            # initial temperature [K]

    @property
    def thermal_diffusivity(self) -> float:
        """alpha = k / (rho * c_p) in m^2/s."""
        return self.true_conductivity_k / (self.density_rho * self.specific_heat_cp)


CONFIG = BladeConfig()
