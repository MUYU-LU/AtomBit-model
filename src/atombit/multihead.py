"""Two conservative domain energies on a shared AtomBit parity backbone.

SPICE keeps the original ``blocks.*.readout`` and ``scale_shift`` state keys.
OMC has ``omc_readouts.*`` and its own ``omc_scale_shift`` (initially mean=0,
std=1). Both return residual graph energies in eV; neither adds elemental E0
or another domain's constant. Set each domain's scale explicitly before use.
OMC force/stress-only supervision leaves the additive energy gauge unfitted.

Use ``predict(model.for_head('omc'), batch, ...)`` for conservative derivatives.
Construct the optimizer and save checkpoints on the owning MultiHeadAtomBit.
Reconstruct that class with the saved config and load its full state_dict;
the legacy single-head checkpoint loader is intentionally unchanged.
"""
from __future__ import annotations

from copy import deepcopy

from torch import nn

from .config import AtomBitConfig
from .model import AtomBit
from .readout import ScaleShift


class MultiHeadAtomBit(AtomBit):
    """One backbone, independent per-block scalar energy readouts for two domains."""

    HEADS = ("spice", "omc")

    def __init__(self, config: AtomBitConfig) -> None:
        if not isinstance(config, AtomBitConfig):
            raise TypeError("MultiHeadAtomBit requires an AtomBitConfig")
        # Fail before allocating modules or consuming RNG. Unsupported energy
        # bypasses must not silently become shared domain-energy contributions.
        if not config.use_parity:
            raise ValueError("MultiHeadAtomBit requires a natural/full parity backbone")
        if config.use_les or config.use_direct_force or config.use_zbl:
            raise ValueError("MultiHeadAtomBit does not support LES/direct-force/ZBL")
        supported_extensions = {
            "off", "factorial", "complete-factorial", "path-radial",
            "separated-path-channel", "path-specific-basis",
            "route-gate-keep", "route-gate-split", "route-gate-remove",
        }
        if (config.parity_extension not in supported_extensions
                or config.parity_factorial_terminal_cross):
            raise ValueError("MultiHeadAtomBit does not support cross/auxiliary energy readouts")
        super().__init__(config)
        # Copy only readouts after every original initialization. Deepcopy does
        # not consume RNG, so SPICE and caller RNG are exactly the old baseline.
        self.omc_readouts = nn.ModuleList([deepcopy(block.readout) for block in self.blocks])
        self.omc_scale_shift = ScaleShift(mean=0.0, std=1.0)

    @classmethod
    def _validate_head(cls, head: str) -> None:
        if head not in cls.HEADS:
            raise ValueError(f"head must be one of {cls.HEADS}, got {head!r}")

    def forward(self, data, capture_weights=False, capture_descriptors=False,
                capture_les=False, *, head="spice"):
        """Compute only the selected head; head selection is local to this call."""
        self._validate_head(head)
        if head == "spice":
            return super().forward(data, capture_weights, capture_descriptors, capture_les)
        return super().forward(
            data, capture_weights, capture_descriptors, capture_les,
            readout_overrides=self.omc_readouts, scale_shift_override=self.omc_scale_shift,
        )

    def for_head(self, head: str) -> "_EnergyHeadView":
        """Return a fixed-head prediction view; no module/parameter copy or cache."""
        self._validate_head(head)
        return _EnergyHeadView(self, head)


class _EnergyHeadView(AtomBit):
    """Non-owning module facade, including AtomBit's empty-edge derivative contract.

    No child modules are registered here. Parameter/buffer access and train/eval
    delegate to the owner; train/eval thus applies to the shared model. Saving
    through a view also returns the owner's complete, two-head state. The fixed
    head selection itself is outside the module state and is never mutated by
    forward. Create a separate view to select the other domain.
    """

    def __init__(self, owner: MultiHeadAtomBit, head: str) -> None:
        # Deliberately skip AtomBit construction and nn.Module child registration.
        nn.Module.__init__(self)
        object.__setattr__(self, "_owner", owner)
        object.__setattr__(self, "_head", head)
        self.training = owner.training

    @property
    def cfg(self):
        return self._owner.cfg

    @property
    def blocks(self):
        return self._owner.blocks

    @property
    def head(self):
        return self._head

    def forward(self, data, capture_weights=False, capture_descriptors=False, capture_les=False):
        return self._owner(data, capture_weights, capture_descriptors, capture_les, head=self._head)

    def named_parameters(self, prefix="", recurse=True, remove_duplicate=True):
        return self._owner.named_parameters(prefix, recurse, remove_duplicate)

    def named_buffers(self, prefix="", recurse=True, remove_duplicate=True):
        return self._owner.named_buffers(prefix, recurse, remove_duplicate)

    def train(self, mode=True):
        self._owner.train(mode)
        self.training = mode
        return self

    def _apply(self, fn, recurse=True):
        self._owner._apply(fn, recurse)
        return self

    def state_dict(self, *args, **kwargs):
        return self._owner.state_dict(*args, **kwargs)

    def load_state_dict(self, *args, **kwargs):
        return self._owner.load_state_dict(*args, **kwargs)
