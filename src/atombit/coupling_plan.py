"""Static O(3) planner. No dependency on torch, devices or tensor layouts."""
from dataclasses import dataclass
from itertools import product
from sys import float_info

Type = tuple[int, int]
Route = tuple[Type, Type, Type]
SCALAR = (0, 1)
VECTOR = (1, -1)


def natural(l):
    return l, (-1)**l


def _at_order(l, full):
    return ((l, 1), (l, -1)) if full else (natural(l),)


def types(cap, full):
    return tuple(t for l in range(cap+1) for t in _at_order(l, full))


def _integer(x, name, low=0, high=None):
    if type(x) is not int or x < low or (high is not None and x > high):
        raise ValueError(f"{name} must be an integer >= {low}" +
                         (f" and <= {high}" if high is not None else ""))
    return x


def _mapping(x, name, allowed=None):
    if not isinstance(x, dict):
        raise ValueError(f"{name} must be a mapping")
    if allowed is not None and x.keys() - allowed:
        raise ValueError(f"unknown {name} options: {x.keys() - allowed}")
    return x


def generate_paths(l1_max, l2_max, out_max, *, full=False, rule=None, identical=False):
    """Ordered angular triples. For identical operands the first orientation wins."""
    for n in (l1_max, l2_max, out_max):
        _integer(n, "lmax")
    rule = _mapping({} if rule is None else rule, "coupling",
                    {"mode", "include", "exclude", "restriction"})
    mode, restriction = rule.get("mode", "auto"), rule.get("restriction")
    if mode not in ("auto", "manual") or restriction not in (None, "l1_le_l2"):
        raise ValueError("expected coupling mode auto/manual and restriction null/l1_le_l2")
    if (mode == "auto" and "include" in rule) or (mode == "manual" and "exclude" in rule):
        raise ValueError("use include only with manual, exclude only with auto")
    choices = rule.get("include" if mode == "manual" else "exclude", [])
    if not isinstance(choices, list) or (mode == "manual" and not choices):
        raise ValueError("manual requires nonempty include, path lists must be lists")
    legal = [(a, b, c) for a in range(l1_max+1) for b in range(l2_max+1)
             for c in range(abs(a-b), min(a+b, out_max)+1, 1 if full else 2)
             if restriction is None or a <= b]
    def key(a, b, c):
        return (min(a, b), max(a, b), c) if identical else (a, b, c)
    specified = {}
    for row in choices:
        if (not isinstance(row, (tuple, list)) or len(row) != 3
                or any(type(x) is not int for x in row) or tuple(row) not in legal):
            raise ValueError(f"illegal coupling {row}: check bounds, triangle, parity and restriction")
        k = key(*row)
        if k in specified:
            raise ValueError(f"duplicate coupling {row}")
        specified[k] = tuple(row)
    if mode == "manual":
        return tuple(specified.values())
    return tuple(dict.fromkeys(key(*r) for r in legal if key(*r) not in specified))


def _routes(left, right, caps, rule, full, same, stage, dropped, shared=False):
    # A global mask may name orders absent from this layer. Validate the
    # mathematical rule once against the supported space, then intersect.
    if shared and rule:
        _mapping(rule, "coupling")
        candidates = rule.get("include", rule.get("exclude", []))
        if not isinstance(candidates, list):
            raise ValueError("coupling path list required")
        bound = max([*caps, *(x for r in candidates if isinstance(r,(tuple,list))
                              for x in r if type(x) is int)])
        triples = generate_paths(bound, bound, bound, full=full, rule=rule, identical=same)
        triples = [r for r in triples if all(x<=limit for x,limit in zip(r,caps))]
    else:
        triples = generate_paths(*caps, full=full, rule=rule, identical=same)
    def canonical(a, b, c):
        if same and a > b:
            return b, a, c
        return a, b, c
    allowed = {canonical(*row) for row in triples}
    for row in generate_paths(*caps, full=full, identical=same):
        if row not in allowed:
            dropped.append((stage, row, "filtered"))
    seen, result = set(), []
    for a, b, c in triples:
        # A signed output has exactly the product parity of its inputs.
        for x, y in product(_at_order(a, full), _at_order(b, full and stage != "message")):
            z = (c, x[1]*y[1])
            path = x, y, z
            if same and (y, x, z) in seen:
                continue
            seen.add(path)
            if x not in left or y not in right:
                dropped.append((stage, path, "unreachable input"))
            elif same and x == y and c % 2:
                dropped.append((stage, path, "antisymmetric self product"))
            else:
                result.append(path)
    return tuple(result)


@dataclass
class Plan:
    inputs: dict
    input_cap: int
    edges: int
    messages: int
    density: int
    output_cap: int
    widths: tuple
    caps: tuple
    tree: dict
    routes: dict
    available: dict
    outputs: dict
    gates: tuple
    joint: bool
    joint_eps: float
    fusion: str
    radial: bool
    dropped: list
    force: bool = False
    normalized: tuple = ()
    eqffn: str = "off"


def _widths(row, name, cap, default):
    seq = row.get(name, [default]*(cap+1))
    if not isinstance(seq, (list, tuple)) or len(seq) != cap+1:
        raise ValueError(f"{name} requires {cap+1} entries for l=0..{cap}")
    return tuple(_integer(x, name, 1, None) for x in seq)


def _orders(mapping, degree, label, local):
    out = {}
    for key, val in _mapping(mapping, label).items():
        s = str(key).removeprefix("order_")
        if not s.isdecimal() or int(s) < 2 or (local and int(s) > degree) or int(s) in out:
            raise ValueError(f"invalid or duplicate {label} order {key}")
        out[int(s)] = val
    return out


def _joint_eps(value):
    if type(value) not in (float, int) or not 0 < value <= float_info.max:
        raise ValueError("joint_norm_eps must be a finite positive number")
    return float(value)


def _layer(cfg, row, previous, prev_cap, index):
    _mapping(row, "layer", {"node_lmax_in", "edge_lmax", "message_lmax", "density_lmax",
        "node_lmax_out", "correlation", "product_lmax", "node_channels", "density_channels",
        "product_tree", "message_coupling", "product_coupling", "coupling", "gate",
        "joint_norm", "joint_norm_eps", "path_fusion", "path_radial", "eqffn"})
    # D: gate the hidden representations, then refine only 0+ at the last readout.
    eqffn = row.get("eqffn", "scalar" if index == cfg.num_layers - 1 else "gated")
    if eqffn not in ("off", "scalar", "gated", "linear"):
        raise ValueError("eqffn must be off, scalar, gated or linear")
    def limit(key, default):
        return _integer(row.get(key, default), key)
    full = cfg.parity_mode == "full"
    li = limit("node_lmax_in", prev_cap)
    if index and li > prev_cap:
        raise ValueError("node_lmax_in exceeds previous node_lmax_out")
    inputs = {t: w for t, w in previous.items() if t[0] <= li}
    edge = limit("edge_lmax", cfg.edge_lmax)
    msg = limit("message_lmax", edge)
    den = limit("density_lmax", msg)
    out = limit("node_lmax_out", den)
    degree = _integer(row.get("correlation", cfg.correlation), "correlation", 1, None)
    caps = row.get("product_lmax", [den]*degree)
    if not isinstance(caps, (list, tuple)) or len(caps) != degree:
        raise ValueError("product_lmax needs one limit per correlation order")
    caps = tuple(_integer(c, "product_lmax") for c in caps)
    widths = _widths(row, "density_channels", den, cfg.hidden_dim)
    nodes = _widths(row, "node_channels", out, cfg.hidden_dim)
    dropped = []
    default = row.get("coupling", cfg.coupling or {})
    rule = row.get("message_coupling", row.get("coupling", default if cfg.message_coupling is None else cfg.message_coupling))
    routes = {1: _routes(inputs, types(edge, False), (li, edge, msg), rule, full,
                         False, "message", dropped, "message_coupling" not in row and "coupling" not in row)}
    available = {1: {z for _, _, z in routes[1] if z[0] <= min(den, caps[0])}}
    tree = {}
    def orders(label):
        return {**_orders(getattr(cfg, label) or {}, degree, label, False),
                **_orders(row.get(label, {}), degree, label, True)}
    branches, rules = orders("product_tree"), orders("product_coupling")
    local_rules = _orders(row.get("product_coupling", {}), degree, "product_coupling", True)
    for k in range(2, degree+1):
        pair = branches.get(k, [k-1, 1])
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or
                any(type(p) is not int or p <= 0 for p in pair) or sum(pair) != k):
            raise ValueError(f"product_tree[{k}] needs two positive orders summing to {k}")
        u, v = tree[k] = tuple(pair)
        bounds = caps[u-1], caps[v-1], caps[k-1]
        routes[k] = _routes(available[u], available[v], bounds, rules.get(k, default),
                            full, u == v, f"order_{k}", dropped, k not in local_rules and "coupling" not in row)
        available[k] = {z for _, _, z in routes[k]}
    reachable = set(inputs).union(*available.values())
    outputs = {t: nodes[t[0]] for t in types(out, full) if t in reachable}
    gate = row.get("gate", cfg.gate if cfg.gate is not None else {})
    if type(gate) is bool:
        gate = {"enabled": gate}
    _mapping(gate, "gate", {"enabled", "lmax", "include_pseudo"})
    enabled = gate.get("enabled", cfg.use_gating)
    pseudo = gate.get("include_pseudo", full)
    gate_cap = _integer(gate.get("lmax", li), "gate.lmax")
    gates = tuple(t for t in inputs if enabled and t[0] <= gate_cap and
                  (pseudo or natural(t[0]) == t))
    joint = row.get("joint_norm", cfg.block_joint_norm)
    joint_eps = _joint_eps(row.get("joint_norm_eps", cfg.joint_norm_eps))
    radial = row.get("path_radial", True)
    fusion = row.get("path_fusion", cfg.path_fusion)
    if any(type(x) is not bool for x in (enabled, pseudo, joint, radial)):
        raise ValueError("gate.enabled/include_pseudo, joint_norm and path_radial must be boolean")
    if fusion not in ("off", "route", "route_gate"):
        raise ValueError("path_fusion must be off, route or route_gate")
    return Plan(inputs, li, edge, msg, den, out, widths, caps, tree, routes, available,
                outputs, gates, joint, joint_eps, fusion, radial, dropped, eqffn=eqffn)


def compile_plans(cfg):
    """First compute reachability, then mark live typed values from every head."""
    rows = cfg.layers
    _joint_eps(cfg.joint_norm_eps)
    _integer(cfg.edge_lmax, "edge_lmax")
    _integer(cfg.correlation, "correlation", 1)
    if not isinstance(rows, list) or not rows or len(rows) != cfg.num_layers:
        raise ValueError("num_layers must match nonempty layers")
    for key in ("coupling", "message_coupling", "product_tree", "product_coupling"):
        value = getattr(cfg, key)
        if value is not None:
            _mapping(value, key)
    first = _mapping(rows[0], "layers[0]")
    geo = cfg.geometry_init if cfg.geometry_init is not None else {}
    if type(geo) is bool:
        geo = {"enabled": geo}
    _mapping(geo, "geometry_init", {"enabled", "lmax", "channels", "update_scalar"})
    enabled = geo.get("enabled", cfg.geometric_preembedding or bool(geo))
    update = geo.get("update_scalar", cfg.geometric_preembedding and not cfg.geometric_preembedding_high_only)
    if type(enabled) is not bool or type(update) is not bool or (update and not enabled):
        raise ValueError("invalid geometry_init.enabled/update_scalar")
    cap = _integer(geo.get("lmax", first.get("node_lmax_in", first.get("edge_lmax", cfg.edge_lmax)))
                   if enabled else 0, "geometry_init.lmax")
    widths = _widths(geo, "channels", cap, cfg.hidden_dim)
    if enabled and cap > _integer(first.get("node_lmax_in", cap), "node_lmax_in"):
        raise ValueError("geometry_init.lmax exceeds the first node_lmax_in")
    if widths[0] != cfg.hidden_dim:
        raise ValueError("geometry_init.channels[0] must equal hidden_dim")
    previous = {natural(l): w for l, w in enumerate(widths)}
    plans = []
    for i, row in enumerate(rows):
        try:
            plan = _layer(cfg, row, previous, cap, i)
        except ValueError as e:
            raise ValueError(f"layers[{i}]: {e}") from e
        plans.append(plan)
        previous, cap = plan.outputs, plan.output_cap
    for field in ("product_tree", "product_coupling"):
        mapping = getattr(cfg, field)
        if mapping is not None:
            _orders(mapping, max(len(p.caps) for p in plans), field, True)
    needed = set()
    for plan in reversed(plans):
        needed.add(SCALAR)  # every block has its own energy readout, also covers LES
        plan.force = cfg.use_direct_force and VECTOR in plan.outputs
        if plan.force:
            needed.add(VECTOR)
        # EqFFN normalizes just the transmitted types, so its presence never
        # revives a pruned output (in particular 0- in the scalar readout layer).
        plan.outputs = {t:w for t,w in plan.outputs.items() if t in needed}
        live = {k: ts & needed for k, ts in plan.available.items()}
        for k in reversed(plan.routes):
            keep = []
            for r in plan.routes[k]:
                x, y, z = r
                if z not in live[k]:
                    plan.dropped.append(("message" if k == 1 else f"order_{k}", r,
                                         "outside density/A cap" if k == 1 and z not in plan.available[1]
                                         else "no downstream use"))
                    continue
                keep.append(r)
                if k > 1:
                    u, v = plan.tree[k]
                    live[u].add(x)
                    live[v].add(y)
            plan.routes[k] = tuple(keep)
        plan.available = {k: tuple(sorted(ts)) for k,ts in live.items()}
        if not plan.routes[1]:
            plan.gates = ()
        used = {x for x,_,_ in plan.routes[1]}.union(plan.gates)
        needed = set(plan.inputs).intersection(plan.outputs) | used
        if plan.joint and used:
            needed.update(plan.inputs)  # shared denominator
        plan.normalized = tuple(t for t in plan.inputs if t in used)
        plan.inputs = {t:w for t,w in plan.inputs.items() if t in needed}
    if cfg.use_direct_force and not any(p.force for p in plans):
        raise ValueError("direct force requires at least one reachable 1- node output")
    if not any(p.routes[1] for p in plans) and not update:
        raise ValueError("no message reaches any output head")
    return plans, update
