"""VesselProof: reproducible vascular-measurement research utilities."""

from .phantoms import PhantomConfig, generate_phantom, validate_phantom
from .geometry import physical_to_voxel, voxel_to_physical

__all__ = ["PhantomConfig", "generate_phantom", "validate_phantom", "physical_to_voxel", "voxel_to_physical"]
__version__ = "0.2.0"
