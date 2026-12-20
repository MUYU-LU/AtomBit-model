"""Validated, serializable architecture configuration for AtomBit.

Defaults describe a new model, not the architecture of any released weights.
Legacy checkpoints must supply every architecture field through ``from_legacy``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from math import isfinite
from typing import Any

_UNSET = object()
PLAN_FIELDS = {"layers", "coupling", "message_coupling", "product_coupling",
               "product_tree", "gate", "geometry_init", "joint_norm_eps",
               "edge_lmax", "correlation"}


def read_config_file(path):
    from pathlib import Path
    import json
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() not in {".yml", ".yaml"}:
        return json.loads(text)
    import yaml
    import re
    class Loader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            result = super().construct_mapping(node, deep=deep)
            if len(result) != len(node.value):
                raise ValueError(f"duplicate YAML key near {node.start_mark}")
            return result
    # Preserve option strings like "off" (YAML 1.2 boolean spelling).
    Loader.yaml_implicit_resolvers = {
        k: [(tag, rx) for tag, rx in entries if tag != "tag:yaml.org,2002:bool" or k in "tTfF"]
        for k, entries in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }
    # Permit YAML 1.2 scientific notation without a decimal point, e.g. 1e-6.
    Loader.add_implicit_resolver("tag:yaml.org,2002:float",
                                 re.compile(r"^[-+]?[0-9]+[eE][-+]?[0-9]+$"),
                                 list("-+0123456789"))
    try:
        return yaml.load(text, Loader=Loader)
    except yaml.YAMLError as e:
        raise ValueError(f"invalid YAML: {e}") from e


PathKey = tuple[int, int, int, str]


def default_active_paths() -> dict[PathKey, bool]:
    """Return the ordered tensor-product paths of the reference architecture."""
    return {
        (0, 0, 0, "prod"): True,
        (0, 1, 1, "prod"): True,
        (1, 0, 1, "prod"): True,
        (0, 2, 2, "prod"): True,
        (2, 0, 2, "prod"): True,
        (1, 1, 0, "dot"): True,
        (1, 1, 1, "cross"): True,
        (1, 1, 2, "outer"): True,
        (2, 1, 1, "mat_vec"): True,
        (1, 2, 1, "vec_mat"): True,
        (2, 2, 0, "double_dot"): True,
        (2, 2, 2, "mat_mul_sym"): True,
        (1, 2, 2, "vec_cross_tensor"): True,
        (2, 1, 2, "tensor_cross_vector"): True,
        (2, 2, 1, "tensor_commutator"): True,
    }


BLOCK_OPTIONS = {
    "norm_l1": {"equivariant_norm", "identity_norm"},
    "norm_l2": {"equivariant_norm", "identity_norm"},
    "coupling": {"leibniz"},
    "gating": {"physics_gating", "identity_gating"},
    "density": {"cartesian_density"},
    "readout": {"mlp_readout"},
}


def _json_data(value: Any, location: str) -> Any:
    """Copy pure data, rejecting unsupported values instead of stringifying them."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError(f"{location} must contain finite numbers")
        return value
    if isinstance(value, (list, tuple)):
        return [_json_data(item, f"{location}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError(f"{location} must use string keys")
        return {key: _json_data(item, f"{location}.{key}") for key, item in value.items()}
    raise TypeError(f"{location} contains unsupported value type {type(value).__name__}")


def _parse_paths(paths: Any) -> dict[PathKey, bool]:
    if isinstance(paths, Mapping):
        pairs = list(paths.items())
    elif isinstance(paths, list):
        pairs = []
        for item in paths:
            if isinstance(item, Mapping):
                required = {"l_in", "l_edge", "l_out", "op"}
                if not required <= item.keys() or item.keys() - (required | {"active"}):
                    raise ValueError("active_paths entries require l_in, l_edge, l_out, op and optional active")
                key = (item["l_in"], item["l_edge"], item["l_out"], item["op"])
                pairs.append((key, item.get("active", True)))
            elif isinstance(item, (list, tuple)) and len(item) == 4:
                pairs.append((tuple(item), True))
            else:
                raise TypeError("active_paths entries must be mappings or four-item paths")
    else:
        raise TypeError("active_paths must be an ordered mapping or a list")
    supported = default_active_paths()
    parsed = {}
    for raw_key, active in pairs:
        if not isinstance(raw_key, (tuple, list)) or len(raw_key) != 4:
            raise TypeError("a tensor-product path must contain three degrees and an operation")
        key = tuple(raw_key)
        if any(type(degree) is not int for degree in key[:3]) or not isinstance(key[3], str):
            raise TypeError("path degrees must be integers and operation must be a string")
        if key not in supported:
            raise ValueError(f"unsupported tensor-product path {key!r}")
        if type(active) is not bool:
            raise TypeError(f"active flag for {key!r} must be a boolean")
        if key in parsed:
            raise ValueError(f"duplicate tensor-product path {key!r}")
        parsed[key] = active
    return parsed


@dataclass
class AtomBitConfig:
    """Architecture only; paths preserve insertion order for numeric parity.

    ``legacy_extras`` records historical training/provenance attributes. They do
    not override architecture fields and are never interpreted by the model.
    A supplied element map is canonicalized by the model to sorted unique Z,
    matching the legacy embedding order. An empty map means 1..num_atom_types.
    """

    independent_density: str = "off"
    independent_density_seed: int = 92001
    independent_density_coeff_sha256: str = ""
    fixed_degree_scale: float | None = None
    cutoff: float = 6.0
    num_rbf: int = 8
    full_lmax3: bool = False
    full_lmax3_seed: int = 2026111501
    full_lmax3_asset_sha256: str = ""
    internal_lmax3: bool = False
    internal_lmax4: bool = False
    internal_lmax3_seed: int = 2026121001
    internal_lmax3_asset_sha256: str = ""
    radial_product_gate: bool = False
    radial_product_gate_seed: int = 86001
    path_fusion: str = 'off'
    first_path_fusion: bool = False
    parity_gate_inputs: bool = False
    selective_112: bool = False
    selective_222: bool = False
    coupling_gate: str = "off"
    coupling_gate_seed: int = 0
    edge_mask: str = "off"
    typed_edge_mask: tuple[str, ...] = ()
    aa_mask: str = "off"
    aa_gate: str = "off"
    aa_gate_seed: int = 0
    gate_joint: bool = False
    scalar_bias: bool = False
    gate_joint_seed: int = 0
    hidden_dim: int = 128
    num_layers: int = _UNSET
    num_atom_types: int = 100
    atom_types_map: list[int] = field(default_factory=list)
    use_L1: bool = True
    use_L2: bool = True
    use_density_product: bool = False
    density_product_seed: int = 2026110201
    use_parity: bool = False
    parity_mode: str = _UNSET
    node_initialization_impl: str = "legacy"
    esen_initialization_seed: int = 20261015
    esen_edge_channels: int = 128
    esen_num_distance_basis: int = 512
    esen_distance_function: str = "gaussian"
    esen_use_envelope: bool = False
    esen_max_num_elements: int = 100
    initialization_joint_norm: str = "off"
    preembedding_degree: bool = True
    block_joint_norm: bool = _UNSET
    block_joint_norm_second_only: bool = False
    norm_unified_eps: bool = False
    norm_fp64: bool = False
    true_radial_distance: bool = False
    unit_direction: bool = False
    stable_bessel: bool = False

    geometric_preembedding_high_only: bool = False
    geometric_preembedding: bool = False
    geometric_preembedding_seed: int = 20261015
    density_update_order: int = 0
    density_update_seed: int = 2026111001
    density_coeff_sha256: str = ""
    parity_extension: str = "off"
    parity_extension_seed: int = 2026110304
    parity_extension_rank: int = 4
    parity_factorial_radial: str = "off"
    parity_factorial_gate_distance: bool = True
    parity_factorial_terminal_cross: bool = False
    parity_factorial_route_gate: bool = False
    use_gating: bool = True
    use_direct_force: bool = False
    use_zbl: bool = False
    zbl_mode: str = "additive"
    zbl_cutoff_mode: str = "cordero"
    zbl_partition_alpha: float = 0.4
    zbl_partition_beta: float = 0.3
    use_les: bool = False
    use_l3: bool = False
    l3_channels: int = 8
    l3_seed: int = 2026102601
    les_boundary: str = "unspecified"
    les_sigma: float = 1.0
    les_dl: float = 2.0
    les_remove_self_interaction: bool = True
    les_head_seed: int = 2026102101
    les_max_grid_points: int = 1000000
    les_max_phase_elements: int = 16000000
    degree_norm: str = _UNSET
    angular_branch_order: int = 0
    angular_branch_channels: int = 8
    angular_branch_fusion: str = "post_mlp"
    correlation_order: int = 0
    correlation_seed: int = 2026101501
    correlation_scale_fusion: str = "coupled"
    active_paths: dict[PathKey, bool] = field(default_factory=default_active_paths)
    block_impls: dict[str, str] = field(default_factory=dict)
    outer_impl: int = 1
    mat_mul_sym_impl: int = 1
    gating_impl: int = 1
    legacy_extras: dict[str, Any] = field(default_factory=dict)

    layers: list[dict] | None = None
    coupling: dict | None = None
    message_coupling: dict | None = None
    product_coupling: dict | None = None
    product_tree: dict | None = None
    gate: dict | bool | None = None
    geometry_init: dict | bool | None = None
    joint_norm_eps: float | None = _UNSET
    edge_lmax: int | None = _UNSET
    correlation: int | None = _UNSET

    @classmethod
    def from_yaml(cls, path):
        data = read_config_file(path)
        return cls.from_dict(data["model"] if isinstance(data, dict) and set(data)=={"model"} else data)

    def _validate_planned(self):
        shared = set("""hidden_dim num_layers num_atom_types atom_types_map cutoff num_rbf
            use_gating use_direct_force use_zbl zbl_mode zbl_cutoff_mode zbl_partition_alpha
            zbl_partition_beta use_les les_boundary les_sigma les_dl les_remove_self_interaction
            les_head_seed les_max_grid_points les_max_phase_elements degree_norm fixed_degree_scale
            active_paths legacy_extras""".split())
        # Reuse the existing checks for graphs, radial features, and output heads.
        base = type(self)(**{name:getattr(self, name) for name in shared})
        self.active_paths = base.active_paths
        self.cutoff = base.cutoff
        if self.active_paths != default_active_paths():
            raise ValueError("layers requires message_coupling instead of legacy active_paths")
        if self.parity_mode not in ("natural", "full"):
            raise ValueError("parity_mode must be natural or full")
        if type(self.use_parity) is not bool:
            raise ValueError("use_parity must be boolean")
        self.use_parity = True
        options = set("""use_parity parity_mode block_joint_norm path_fusion
            true_radial_distance unit_direction stable_bessel norm_fp64 norm_unified_eps
            geometric_preembedding geometric_preembedding_high_only preembedding_degree
            geometric_preembedding_seed""".split())
        for f in fields(self):
            key = f.name
            if key in PLAN_FIELDS or key in shared:
                continue
            val = getattr(self, key)
            if key in options:
                if type(val) is not type(getattr(base,key)):
                    raise ValueError(f"invalid type for {key}")
            elif val != getattr(base,key) and not (key == "typed_edge_mask" and val == []):
                raise ValueError(f"{key} cannot be combined with layers")
        def canonical(x):
            if isinstance(x, dict):
                y = {str(k):canonical(v) for k,v in x.items()}
                if len(y) != len(x):
                    raise ValueError("duplicate order key")
                return y
            if isinstance(x, (tuple,list)):
                return [canonical(v) for v in x]
            return x
        for key in PLAN_FIELDS:
            setattr(self, key, _json_data(canonical(getattr(self, key)), key))

        from .coupling_plan import compile_plans
        self._execution_plan = compile_plans(self)
        # Keep the resolved modes in the canonical config and future checkpoints.
        # The layer dictionaries above are independent copies of the input.
        for row, plan in zip(self.layers, self._execution_plan[0]):
            row["eqffn"] = plan.eqffn

    def __post_init__(self) -> None:
        planned = self.layers is not None
        if self.edge_lmax is _UNSET:
            self.edge_lmax = 2 if planned else None
        if self.correlation is _UNSET:
            self.correlation = 2 if planned else None
        if self.degree_norm is _UNSET:
            self.degree_norm = "smooth_rms" if planned else "hard"
        if self.block_joint_norm is _UNSET:
            self.block_joint_norm = planned
        if self.joint_norm_eps is _UNSET:
            self.joint_norm_eps = (1e-5 if self.norm_unified_eps else 1e-6) if planned else None
        if self.num_layers is _UNSET:
            self.num_layers = len(self.layers) if isinstance(self.layers, list) else 4
        if self.parity_mode is _UNSET:
            self.parity_mode = "natural" if self.layers is not None else "full"
        self.validate()

    def c2_geometric_input(self) -> bool:
        """High-only geometry on C2 or the J12 internal-four C3 control."""
        return (self.geometric_preembedding and self.geometric_preembedding_high_only
                and self.preembedding_degree and self.initialization_joint_norm == 'off'
                and self.radial_product_gate and self.path_fusion == 'route'
                and self.block_joint_norm and self.num_layers == 2
                and (self.density_update_order == 2 or
                     (self.internal_lmax4 and self.density_update_order == 3
                      and not self.block_joint_norm_second_only))
                and not self.parity_factorial_terminal_cross
                and self.node_initialization_impl == 'legacy')

    def validate(self) -> None:
        if self.layers is not None:
            self._validate_planned()
            return
        if any(getattr(self, key) is not None for key in PLAN_FIELDS - {"layers"}):
            raise ValueError("coupling, gate and geometry options require layers")
        if not isinstance(self.typed_edge_mask, (list, tuple)) or any(not isinstance(x, str) for x in self.typed_edge_mask):
            raise TypeError('typed_edge_mask must be a sequence of route names')
        if len(self.typed_edge_mask) != len(set(self.typed_edge_mask)):
            raise ValueError('duplicate typed edge route')
        if self.typed_edge_mask:
            from .parity import ROUTES, route_name
            allowed = {route_name(r) for r in ROUTES}
            if set(self.typed_edge_mask) - allowed:
                raise ValueError('unknown typed edge route')
            if not self.use_parity or self.full_lmax3:
                raise ValueError('typed_edge_mask requires lmax2 parity blocks')
        self.typed_edge_mask = tuple(self.typed_edge_mask)
        if type(self.first_path_fusion) is not bool or type(self.parity_gate_inputs) is not bool:
            raise TypeError('first_path_fusion and parity_gate_inputs must be bool')
        if (self.first_path_fusion or self.parity_gate_inputs) and not self.c2_geometric_input():
            raise ValueError('these extensions require high-only geometry with JointNorm')
        if self.parity_gate_inputs and self.parity_mode != 'full':
            raise ValueError('additional parity inputs require full parity')
        if self.path_fusion not in ('off', 'source', 'route', 'source_gate', 'route_gate'):
            raise ValueError('invalid path_fusion')
        if self.path_fusion != 'off':
            internal = self.internal_lmax3 and self.radial_product_gate and not self.parity_factorial_terminal_cross
            legacy = (
                self.use_parity and not (self.internal_lmax3 or self.full_lmax3)
                and (not self.radial_product_gate or (
                    self.path_fusion == 'route' and self.density_update_order == 2
                    and not self.parity_factorial_terminal_cross))
                and self.parity_extension == 'complete-factorial'
                and self.parity_factorial_radial == 'path'
                and not self.parity_factorial_gate_distance and not self.parity_factorial_route_gate
                and self.density_update_order in (2, 3, 4)
                and not (self.gate_joint or self.scalar_bias or self.typed_edge_mask)
                and self.edge_mask == self.aa_mask == self.coupling_gate == self.aa_gate == 'off'
                and self.independent_density == 'off' and not (self.selective_112 or self.selective_222)
                and (not self.geometric_preembedding or self.c2_geometric_input())
                and self.node_initialization_impl != 'esen'
            )
            if self.num_layers != 2 or not self.use_gating or not (internal or legacy):
                raise ValueError('path_fusion requires internal-l3 radial Gate or the two-block l2 path-weighted Gate')
        if type(self.radial_product_gate) is not bool:
            raise TypeError('radial_product_gate must be bool')
        if type(self.radial_product_gate_seed) is not int or not 0 <= self.radial_product_gate_seed < 2**63:
            raise ValueError('radial_product_gate_seed must be an integer in [0,2**63)')
        """Validate all options, including disabled paths and block overrides."""
        if isinstance(self.cutoff, bool) or not isinstance(self.cutoff, (float, int)):
            raise TypeError("cutoff must be a real number")
        if not isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("cutoff must be finite and positive")
        self.cutoff = float(self.cutoff)
        for name in ("num_rbf", "hidden_dim", "num_layers", "num_atom_types", "angular_branch_channels", "l3_channels"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.num_atom_types > 118:
            raise ValueError("num_atom_types must not exceed 118")
        if not isinstance(self.atom_types_map, (tuple, list)):
            raise TypeError("atom_types_map must be a list of atomic numbers")
        if any(type(z) is not int or not 1 <= z <= 118 for z in self.atom_types_map):
            raise ValueError("atom_types_map must contain integer atomic numbers in 1..118")
        self.atom_types_map = list(self.atom_types_map)
        for name in ("use_L1", "use_L2", "use_density_product", "use_parity", "use_gating", "use_direct_force", "use_zbl", "use_les", "les_remove_self_interaction", "use_l3", "full_lmax3", "internal_lmax3"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a boolean")
        if type(self.internal_lmax4) is not bool:
            raise TypeError('internal_lmax4 must be bool')
        if self.internal_lmax4 and not (
                self.internal_lmax3 and self.path_fusion == 'route' and self.radial_product_gate
                and (not self.geometric_preembedding or
                     (self.c2_geometric_input() and self.density_update_order == 3))
                and not self.parity_gate_inputs and self.parity_factorial_radial == 'path'):
            raise ValueError('internal l4 requires the C backbone, with geometry limited to J12 C3')
        if self.internal_lmax3:
            if type(self.internal_lmax3_seed) is not int or not 0 <= self.internal_lmax3_seed < 2**63-1000:
                raise ValueError('invalid internal_lmax3_seed')
            if not isinstance(self.internal_lmax3_asset_sha256, str) or len(self.internal_lmax3_asset_sha256) != 64:
                raise ValueError('internal_lmax3 requires a fixed coefficient SHA256')
            if not self.use_parity or self.density_update_order not in (2,3,4):
                raise ValueError('internal_lmax3 requires parity blocks and density order 2, 3 or 4')
            if self.density_update_order > 2 and (not self.radial_product_gate or self.parity_factorial_terminal_cross):
                raise ValueError('higher internal products require the radial product gate without terminal cross')
            if self.parity_extension not in {'off', 'complete-factorial'} or self.parity_factorial_radial not in {'off', 'path'} or self.parity_factorial_route_gate:
                raise ValueError('internal_lmax3 supports off/path radial weights and output Gate')
            if (self.full_lmax3 or self.use_l3 or (self.geometric_preembedding and not self.c2_geometric_input())
                    or self.node_initialization_impl != 'legacy'
                    or self.aa_gate != 'off' or self.gate_joint or self.scalar_bias
                    or self.selective_112 or self.selective_222 or self.coupling_gate != 'off'
                    or self.edge_mask != 'off' or self.aa_mask != 'off' or self.typed_edge_mask
                    or self.independent_density != 'off' or self.initialization_joint_norm != 'off'
                    or self.norm_fp64 or self.norm_unified_eps
                    or self.true_radial_distance or self.unit_direction or self.stable_bessel):
                raise ValueError('internal_lmax3 must be tested independently of other research extensions')
        if self.les_boundary not in {"unspecified", "periodic_3d", "nonperiodic"}:
            raise ValueError("LES boundary must be unspecified, periodic_3d or nonperiodic")
        if self.node_initialization_impl not in {'legacy','esen'}:
            raise ValueError('invalid node_initialization_impl')
        if self.node_initialization_impl == 'esen':
            if not self.use_parity or not self.use_L1 or not self.use_L2 or self.geometric_preembedding:
                raise ValueError('eSEN requires parity L1/L2 and excludes m079 preembedding')
            if self.esen_distance_function not in {'gaussian','bessel','host_bessel'} or type(self.esen_use_envelope) is not bool:
                raise ValueError('invalid eSEN radial options')
            if self.esen_distance_function=='host_bessel' and (self.esen_num_distance_basis!=self.num_rbf or not self.esen_use_envelope or self.use_zbl):
                raise ValueError('host_bessel requires num_rbf, host envelope and no ZBL')
            for value in [self.esen_edge_channels,self.esen_num_distance_basis,self.esen_max_num_elements]:
                if type(value) is not int or value < 2:raise ValueError('invalid eSEN dimensions')
            if type(self.esen_initialization_seed) is not int or not 0 <= self.esen_initialization_seed < 2**63-1:
                raise ValueError('invalid eSEN seed')
            if self.atom_types_map and max(self.atom_types_map)>=self.esen_max_num_elements:
                raise ValueError('eSEN embedding uses raw Z indices below max_num_elements')
        if type(self.block_joint_norm_second_only) is not bool:
            raise TypeError('block_joint_norm_second_only must be bool')
        if self.block_joint_norm_second_only and not (self.block_joint_norm and self.num_layers == 2):
            raise ValueError('second-only JointNorm requires two blocks and block_joint_norm')
        numerical_flags = [self.block_joint_norm,self.norm_unified_eps,self.norm_fp64,self.true_radial_distance,self.unit_direction,self.stable_bessel]
        if any(type(x) is not bool for x in numerical_flags):
            raise TypeError('numerical policy switches must be bool')
        if any(numerical_flags) and (not self.use_parity or self.full_lmax3 or self.use_l3 or self.use_zbl or self.node_initialization_impl != 'legacy'):
            raise ValueError('numerical policy requires parity lmax2 legacy without ZBL')
        if self.initialization_joint_norm not in ('off','high','all'):
            raise ValueError('invalid initialization_joint_norm')
        if type(self.preembedding_degree) is not bool:
            raise TypeError('preembedding_degree must be bool')
        if not self.preembedding_degree and not self.geometric_preembedding:
            raise ValueError('preembedding_degree off requires preembedding')
        if self.initialization_joint_norm != 'off' and (not self.use_parity or self.node_initialization_impl != 'legacy' or self.full_lmax3 or self.use_l3):
            raise ValueError('initial JointNorm requires parity lmax2 legacy initialization')
        if type(self.geometric_preembedding_high_only) is not bool:
            raise ValueError('geometric_preembedding_high_only must be bool')
        if self.geometric_preembedding_high_only and (not self.geometric_preembedding or self.node_initialization_impl != 'legacy'):
            raise ValueError('high-only requires geometric preembedding and legacy node initialization')
        if type(self.geometric_preembedding) is not bool:
            raise ValueError('geometric_preembedding must be bool')
        if type(self.geometric_preembedding_seed) is not int or not 0 <= self.geometric_preembedding_seed < 2**63-1:
            raise ValueError('invalid geometric_preembedding_seed')
        if self.geometric_preembedding and (not self.use_parity or not self.use_L1 or not self.use_L2 or self.degree_norm != 'smooth_rms' or self.use_zbl):
            raise ValueError('preembedding requires parity L1/L2 smooth_rms without ZBL')
        if type(self.density_update_order) is not int or self.density_update_order not in {0,2,3,4}:
            raise ValueError('density_update_order must be 0,2,3,4')
        if self.density_update_order == 4 and not self.internal_lmax3 and self.path_fusion == 'off':
            raise ValueError('density order 4 requires internal_lmax3 or path fusion')
        if type(self.density_update_seed) is not int or not 0 <= self.density_update_seed < 2**63-2:
            raise ValueError('invalid density_update_seed')
        if self.density_update_order:
            if not self.use_parity or self.num_layers != 2 or not self.use_L1 or not self.use_L2 or not self.use_gating or self.degree_norm != 'smooth_rms':
                raise ValueError('density update requires two parity layers, L1/L2, Gate and smooth_rms')
            if self.parity_extension not in {'off', 'complete-factorial'} or self.use_density_product or self.use_les or self.use_zbl or self.use_l3 or self.angular_branch_order or self.correlation_order or self.use_direct_force:
                raise ValueError('density update cannot combine research extensions')
        if self.parity_extension not in {'off','terminal-cross','density-joint','path-radial','separated-path-channel','path-group-readout','neighbor-moment-readout','edge-tensor-cross','factorial','complete-factorial','path-specific-basis','route-gate-keep','route-gate-split','route-gate-remove'}:
            raise ValueError('unknown parity_extension')
        if type(self.parity_extension_seed) is not int or not 0 <= self.parity_extension_seed < 2**63:
            raise ValueError('parity_extension_seed must be an integer in [0, 2**63)')
        if type(self.parity_extension_rank) is not int or self.parity_extension_rank <= 0:
            raise ValueError('parity_extension_rank must be a positive integer')
        if self.parity_factorial_radial not in {'off', 'path', 'path-channel'}:
            raise ValueError('unknown parity_factorial_radial')
        for name in ('parity_factorial_gate_distance', 'parity_factorial_terminal_cross', 'parity_factorial_route_gate'):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f'{name} must be a boolean')
        if self.parity_extension not in {'factorial', 'complete-factorial'} and (self.parity_factorial_radial != 'off' or not self.parity_factorial_gate_distance or self.parity_factorial_terminal_cross):
            raise ValueError('factorial axes require parity_extension=factorial')
        if self.parity_factorial_route_gate and self.parity_extension != 'complete-factorial':
            raise ValueError('route factorial axis requires complete-factorial')
        if self.parity_extension == 'complete-factorial' and (self.parity_factorial_radial == 'path-channel' or not self.use_gating or self.parity_extension_rank != 4):
            raise ValueError('complete-factorial requires off/path radial, gating and rank4 initialization stream')
        if self.parity_extension == 'factorial' and self.parity_extension_rank != 4:
            raise ValueError('factorial fixes parity_extension_rank=4')
        if self.parity_extension == 'factorial' and not self.use_gating:
            raise ValueError('factorial requires gating')
        if self.parity_extension in {'route-gate-keep','route-gate-split','route-gate-remove'} and (not self.use_gating or self.parity_extension_rank != 4):
            raise ValueError('route gates require gating and rank4')
        if self.parity_extension == 'separated-path-channel' and not self.use_gating:
            raise ValueError('separated-path-channel requires gating')
        if self.parity_extension != 'off':
            if not self.use_parity or self.num_layers != 2 or not (self.use_L1 and self.use_L2) or self.degree_norm != 'smooth_rms':
                raise ValueError('parity extension requires two parity layers, L1/L2 and smooth_rms')
            if self.use_density_product or self.use_les or self.use_zbl or self.use_l3 or self.angular_branch_order or self.correlation_order or self.use_direct_force:
                raise ValueError('parity extension requires other optional branches disabled')
        if type(self.l3_seed) is not int or not 0 <= self.l3_seed < 2**63:
            raise ValueError("l3_seed must be an integer in [0, 2**63)")
        if self.use_l3:
            if self.use_les or self.use_zbl or self.angular_branch_order or self.correlation_order or self.use_direct_force:
                raise ValueError("l3 requires LES/ZBL/angular/correlation/direct-force disabled")
            if self.num_layers < 2:
                raise ValueError("l3 backbone requires at least two layers")
            if self.angular_branch_fusion != "post_mlp":
                raise ValueError("l3 scalar feedback requires post_mlp fusion")
            if not self.use_gating:
                raise ValueError("initial l3 backbone requires gating enabled")
        if self.use_les and self.les_boundary not in {"periodic_3d", "nonperiodic"}:
            raise ValueError("enabling LES requires an explicit boundary data contract")
        for name in ("les_sigma", "les_dl"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            setattr(self, name, float(value))
        if type(self.les_head_seed) is not int or not 0 <= self.les_head_seed < 2**63:
            raise ValueError("les_head_seed must be an integer in [0, 2**63)")
        for name in ("les_max_grid_points", "les_max_phase_elements"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.use_les and (self.use_zbl or self.use_direct_force):
            raise ValueError("scalar LES research requires ZBL off and conservative gradient forces")
        if self.zbl_mode not in {"additive", "radial", "mixed"}:
            raise ValueError("zbl_mode must be additive, radial, or mixed")
        if self.zbl_cutoff_mode not in {"cordero", "global", "partition"}:
            raise ValueError("zbl_cutoff_mode must be cordero, global, or partition")
        if self.zbl_cutoff_mode in {"global", "partition"} and self.zbl_mode != "additive":
            raise ValueError("global/partition ZBL cutoff supports only additive mode")
        for name in ("zbl_partition_alpha", "zbl_partition_beta"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            setattr(self, name, float(value))
        if not self.use_zbl and self.zbl_mode != "additive":
            raise ValueError("short-range adapters require use_zbl")
        if self.use_zbl:
            if self.use_direct_force:
                raise ValueError("ZBL requires conservative gradient forces")
            from .zbl import validate_zbl_config
            validate_zbl_config(self.atom_types_map or range(1, self.num_atom_types + 1), self.cutoff, self.zbl_cutoff_mode,
                                self.zbl_partition_alpha, self.zbl_partition_beta)
        if self.degree_norm not in {"hard", "smooth_rms"}:
            raise ValueError("degree_norm must be either 'hard' or 'smooth_rms'")
        if self.fixed_degree_scale is not None:
            value = self.fixed_degree_scale
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                raise ValueError("fixed_degree_scale must be finite and positive, or None")
            if self.degree_norm != "smooth_rms":
                raise ValueError("fixed_degree_scale replaces only smooth_rms aggregation")
            self.fixed_degree_scale = float(value)
        if type(self.angular_branch_order) is not int or self.angular_branch_order not in {0, 1, 3}:
            raise ValueError("angular_branch_order must be 0 (disabled), 1 or 3")
        if not isinstance(self.angular_branch_fusion, str) or self.angular_branch_fusion not in {"post_mlp", "pre_mlp"}:
            raise ValueError("angular_branch_fusion must be 'post_mlp' or 'pre_mlp'")
        for name in ("outer_impl", "mat_mul_sym_impl", "gating_impl"):
            if type(getattr(self, name)) is not int or getattr(self, name) != 1:
                raise ValueError(f"{name} supports only 1; extension implementation 4 is unavailable")
        self.active_paths = _parse_paths(self.active_paths)
        if type(self.density_product_seed) is not int or not 0 <= self.density_product_seed < 2**63:
            raise ValueError("density_product_seed must be an integer in [0, 2**63)")
        if self.use_density_product:
            if self.num_layers < 2 or not (self.use_L1 and self.use_L2) or self.degree_norm != "smooth_rms":
                raise ValueError("density product requires two or more layers, L1/L2 and smooth_rms")
            canonical_blocks = {
                "coupling": "leibniz", "density": "cartesian_density",
                "gating": "physics_gating", "norm_l1": "equivariant_norm",
                "norm_l2": "equivariant_norm", "readout": "mlp_readout",
            }
            invalid_blocks = not isinstance(self.block_impls, Mapping) or any(
                canonical_blocks.get(key) != value for key, value in self.block_impls.items()
            )
            if invalid_blocks or self.use_l3 or self.angular_branch_order or self.correlation_order or self.use_direct_force or self.use_les or self.use_zbl:
                raise ValueError("density product requires standard local blocks without other research branches")
            if self.use_parity and self.parity_mode != "full":
                raise ValueError("density product supports legacy or full parity")
        if self.independent_density not in {'off', 'tp', 'scalar'}:
            raise ValueError('independent_density must be off/tp/scalar')
        if type(self.independent_density_seed) is not int or not 0 <= self.independent_density_seed < 2**63:
            raise ValueError('invalid independent density seed')
        if self.independent_density != 'off':
            if not (self.use_parity and self.num_layers == 2 and self.hidden_dim == 64 and self.density_update_order == 2):
                raise ValueError('independent density requires parity two-layer H64 A+AA')
            if self.parity_extension != 'complete-factorial' or self.parity_factorial_radial != 'path' or self.parity_factorial_terminal_cross or self.parity_factorial_gate_distance or self.parity_factorial_route_gate:
                raise ValueError('independent density requires fixed rank07 scaffold')
            if any([self.full_lmax3,self.use_density_product,self.geometric_preembedding,self.block_joint_norm,self.norm_fp64,self.norm_unified_eps,self.true_radial_distance,self.unit_direction,self.stable_bessel,self.selective_112,self.selective_222,self.gate_joint,self.scalar_bias,self.radial_product_gate,self.typed_edge_mask,self.use_les,self.use_zbl]) or self.coupling_gate != 'off' or self.aa_gate != 'off' or self.edge_mask != 'off' or self.aa_mask != 'off' or self.initialization_joint_norm != 'off' or self.node_initialization_impl != 'legacy':
                raise ValueError('unsupported independent density combination')
            if self.independent_density == 'tp' and (len(self.independent_density_coeff_sha256)!=64 or any(c not in '0123456789abcdef' for c in self.independent_density_coeff_sha256)):
                raise ValueError('independent TP requires fixed coefficient SHA')
        if self.parity_mode not in {"full", "natural"}:
            raise ValueError("parity_mode must be full or natural")
        if not self.use_parity and self.parity_mode != "full":
            raise ValueError("parity_mode=natural requires use_parity=True")
        if self.use_parity:
            if not (self.use_L1 and self.use_L2):
                raise ValueError("parity mode requires L1 and L2")
            if self.use_l3 or self.angular_branch_order or self.correlation_order or self.use_direct_force:
                raise ValueError("parity mode does not support l3/angular/correlation/direct-force")
            if self.block_impls:
                raise ValueError("parity mode uses its own blocks; block_impls must be empty")
            if self.active_paths != default_active_paths():
                raise ValueError("parity mode requires all fifteen paths; expands them to thirty parity routes")
        if type(self.correlation_order) is not int or self.correlation_order not in {0, 2, 3}:
            raise ValueError("correlation_order must be 0 (disabled), 2 or 3")
        if type(self.correlation_seed) is not int or not 0 <= self.correlation_seed < 2**63:
            raise ValueError("correlation_seed must be an integer in [0, 2**63)")
        if not isinstance(self.correlation_scale_fusion, str) or self.correlation_scale_fusion not in {"coupled", "scalar_only"}:
            raise ValueError("correlation_scale_fusion must be 'coupled' or 'scalar_only'")
        if self.correlation_scale_fusion == "scalar_only" and not self.correlation_order:
            raise ValueError("scalar_only scale fusion requires a correlation branch")
        if self.correlation_order:
            if self.angular_branch_order:
                raise ValueError("correlation and angular branches cannot be enabled together")
            if not (self.use_L1 and self.use_L2 and self.degree_norm == "smooth_rms"):
                raise ValueError("correlation requires L1/L2 and smooth_rms degree normalization")
            parity_mixing = {"cross", "vec_cross_tensor", "tensor_cross_vector", "tensor_commutator"}
            expected = {path for path in default_active_paths() if path[3] not in parity_mixing}
            enabled = {path for path, active in self.active_paths.items() if active}
            if enabled != expected:
                raise ValueError("correlation requires the fixed eleven O(3)-compatible paths")
        if not isinstance(self.block_impls, Mapping):
            raise TypeError("block_impls must be a mapping")
        for slot, name in self.block_impls.items():
            if slot not in BLOCK_OPTIONS:
                raise ValueError(f"unknown block slot {slot!r}")
            if not isinstance(name, str) or name not in BLOCK_OPTIONS[slot]:
                raise ValueError(f"unsupported component {name!r} for block slot {slot!r}")
        self.block_impls = dict(self.block_impls)
        if not isinstance(self.legacy_extras, Mapping):
            raise TypeError("legacy_extras must be a mapping")
        architecture_fields = {item.name for item in fields(self)} - {"legacy_extras"}
        conflicts = architecture_fields.intersection(self.legacy_extras)
        if conflicts:
            raise ValueError(f"legacy_extras cannot override architecture fields: {sorted(conflicts)}")
        self.legacy_extras = _json_data(self.legacy_extras, "legacy_extras")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, from_checkpoint: bool = False) -> "AtomBitConfig":
        """Read a new model spec or restore a saved architecture without adding FFNs."""
        if not isinstance(payload, Mapping):
            raise TypeError("model config must be a mapping")
        names = {item.name for item in fields(cls)}
        unknown = payload.keys() - names
        if unknown:
            raise ValueError(f"unknown model config fields: {sorted(map(str, unknown))}")
        # Dual-head consumers also reconstruct directly from to_dict() snapshots.
        # These stored every dataclass field, but formerly omitted disabled
        # per-layer FFNs. Compact saved configs use the explicit checkpoint flag.
        if (from_checkpoint or payload.keys() == names) and isinstance(payload.get("layers"), list):
            payload = dict(payload, layers=[
                {"eqffn": "off", **row} if isinstance(row, Mapping) else row
                for row in payload["layers"]
            ])
        return cls(**dict(payload))

    @classmethod
    def from_legacy(cls, payload: Mapping[str, Any]) -> "AtomBitConfig":
        """Migrate a complete legacy config with explicit retention of extra data.

        Missing architecture fields are an error. Callers with older incomplete
        metadata must establish those values from their source before loading.
        """
        if not isinstance(payload, Mapping):
            raise TypeError("legacy model config must be a mapping")
        architecture_fields = {item.name for item in fields(cls)} - {"legacy_extras"} - PLAN_FIELDS
        # Missing optional branch fields preserve historical behavior: disabled,
        # or post-MLP fusion when an existing angular branch is present.
        required_fields = architecture_fields - {
            "aa_gate", "aa_gate_seed", "gate_joint", "gate_joint_seed", "scalar_bias",
            "block_joint_norm_second_only",
            "fixed_degree_scale",
            "independent_density", "independent_density_seed", "independent_density_coeff_sha256",
            "parity_extension", "parity_extension_seed", "parity_extension_rank",
            "parity_factorial_radial", "parity_factorial_gate_distance", "parity_factorial_terminal_cross", "parity_factorial_route_gate",
            "use_density_product", "density_product_seed",
            "use_parity",
            "parity_mode",
            "use_l3", "l3_channels", "l3_seed",
            "full_lmax3", "full_lmax3_seed", "full_lmax3_asset_sha256",
            "internal_lmax3", "internal_lmax3_seed", "internal_lmax3_asset_sha256", "internal_lmax4",
            "radial_product_gate", "radial_product_gate_seed", "path_fusion", "first_path_fusion", "parity_gate_inputs",
            "selective_112", "selective_222", "coupling_gate", "coupling_gate_seed", "edge_mask", "aa_mask", "typed_edge_mask",
            "angular_branch_order", "angular_branch_channels", "angular_branch_fusion",
            "node_initialization_impl", "esen_initialization_seed", "esen_edge_channels", "esen_num_distance_basis", "esen_distance_function", "esen_use_envelope", "esen_max_num_elements", "initialization_joint_norm", "preembedding_degree", "block_joint_norm", "norm_unified_eps", "norm_fp64", "true_radial_distance", "unit_direction", "stable_bessel", "geometric_preembedding_high_only", "geometric_preembedding", "geometric_preembedding_seed", "density_update_order", "density_update_seed", "density_coeff_sha256", "correlation_order", "correlation_seed", "correlation_scale_fusion", "use_zbl", "zbl_mode", "zbl_cutoff_mode",
            "zbl_partition_alpha", "zbl_partition_beta", "use_les", "les_boundary",
            "les_sigma", "les_dl", "les_remove_self_interaction", "les_head_seed",
            "les_max_grid_points", "les_max_phase_elements"
        }
        missing = required_fields - payload.keys()
        if missing:
            raise ValueError(f"legacy model config is missing architecture fields: {sorted(missing)}")
        data = {key: value for key, value in payload.items() if key in architecture_fields}
        existing = payload.get("legacy_extras", {})
        if not isinstance(existing, Mapping):
            raise TypeError("legacy_extras must be a mapping")
        extras = dict(existing)
        for key, value in payload.items():
            if key not in architecture_fields and key != "legacy_extras":
                if key in extras:
                    raise ValueError(f"duplicate legacy attribute {key!r}")
                extras[key] = value
        data["legacy_extras"] = extras
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        """Return independent JSON data without losing tensor-path order."""
        self.validate()
        data = {item.name: getattr(self, item.name) for item in fields(self)}
        if self.layers is None:
            for key in PLAN_FIELDS:
                data.pop(key)
        data["active_paths"] = [
            {"l_in": key[0], "l_edge": key[1], "l_out": key[2], "op": key[3], "active": active}
            for key, active in self.active_paths.items()
        ]
        return _json_data(data, "config")
