"""Material models: dielectrics, conductors, and surface roughness.

Every frequency-dependent model here is expected to be **causal**, and causality is
verified rather than assumed -- see :mod:`fieldsolver.materials.causality`. A
non-causal material model produces a transmission line that responds before it is
excited, which shows up in time-domain simulation as pre-cursor ringing and makes
the extracted loss and delay mutually inconsistent.

Sign convention throughout: the time dependence is ``exp(+j*omega*t)``, so complex
relative permittivity is ``eps_r = eps' - j*eps''`` with ``eps'' >= 0`` for a
passive material, and the loss tangent is ``tan(delta) = eps''/eps'``.
"""

from .anisotropy import (
    UniaxialDielectric,
    laminate_from_resin_content,
    wiener_bounds,
)
from .causality import (
    CausalityReport,
    kramers_kronig_residual,
    minimum_phase_residual,
)
from .conductor import (
    ALUMINIUM,
    ANNEALED_COPPER,
    ELECTRODEPOSITED_COPPER,
    GOLD,
    IMMERSION_TIN,
    NICKEL,
    NICKEL_PHOSPHORUS_HIGH_P,
    NICKEL_PHOSPHORUS_LOW_P,
    SILVER,
    Conductor,
    ConductorStack,
    enig_finish,
)
from .library import (
    LAMINATES,
    LaminateSpec,
    available_laminates,
    laminate,
)
from .dielectric import (
    ColeCole,
    ConstantDielectric,
    Debye,
    DielectricModel,
    DjordjevicSarkar,
    MultipoleDebye,
)
from .roughness import (
    CANNONBALL_ROUGHNESS_FACTOR,
    CANNONBALL_TWO_LEVEL_ROUGHNESS_FACTOR,
    HammerstadJensen,
    Huray,
    RoughnessModel,
    SmoothConductor,
)

__all__ = [
    # dielectric
    "ColeCole",
    "ConstantDielectric",
    "Debye",
    "DielectricModel",
    "DjordjevicSarkar",
    "MultipoleDebye",
    # laminate library
    "LAMINATES",
    "LaminateSpec",
    "available_laminates",
    "laminate",
    # anisotropy
    "UniaxialDielectric",
    "laminate_from_resin_content",
    "wiener_bounds",
    # causality
    "CausalityReport",
    "kramers_kronig_residual",
    "minimum_phase_residual",
    # conductors
    "ALUMINIUM",
    "ANNEALED_COPPER",
    "Conductor",
    "ConductorStack",
    "ELECTRODEPOSITED_COPPER",
    "GOLD",
    "IMMERSION_TIN",
    "NICKEL",
    "NICKEL_PHOSPHORUS_HIGH_P",
    "NICKEL_PHOSPHORUS_LOW_P",
    "SILVER",
    "enig_finish",
    # roughness
    "CANNONBALL_ROUGHNESS_FACTOR",
    "CANNONBALL_TWO_LEVEL_ROUGHNESS_FACTOR",
    "HammerstadJensen",
    "Huray",
    "RoughnessModel",
    "SmoothConductor",
]
