"""Inspection is deliberately outside forward. Costs exclude allocator/autograd state."""
from math import prod
from .parity import ROUTES, STATES, NATURAL, state_name, route_name
from .planned_block import product_width, dims


def count(module):
    return sum(p.numel() for p in module.parameters())


def shapes(types, n):
    return {state_name(t): [n, 2*t[0]+1, w] for t,w in types.items()}


def describe(route):
    return {"l": list(dims(route)), "types": [state_name(t) for t in route]}


def planned(block, n, e, size):
    p = block.plan
    paths, intermediate = {}, {}
    flops = 0
    for k, rows in p.routes.items():
        key = "message" if k == 1 else f"order_{k}"
        paths[key] = [describe(r) for r in rows]
        ws = {t:product_width(p,t) for t in p.available[k]}
        intermediate[f"order_{k}"] = shapes(ws,n)
        for r in rows:
            a,b,c = dims(r)
            per = (2*c+1) if min(a,b)==0 else 2*(2*a+1)*(2*b+1)*(2*c+1)
            flops += (e if k == 1 else n)*ws[r[2]]*per
    gate = block.message.gate
    widths = {t:p.widths[t[0]] for t in p.available[1]}
    density = {t:w*(sum(z==t for _,_,z in p.routes[1]) if p.fusion!="off" else 1)
               for t,w in widths.items()}
    intermediate["edge_basis"] = {f"l{l}_c{w}":[e,2*l+1,w] for l,w in block.message.bases}
    intermediate["messages"] = shapes(density,e)
    intermediate["density"] = shapes(density,n)
    intermediate["outputs"] = shapes(p.outputs,n)
    if gate is not None:
        intermediate["gate"] = {"input":[e,gate.features], "output":[e,sum(gate.sizes)]}
    batches = {"message": sum(1 if g.packed else len(g.indices) for g in block.message.batches)}
    batches.update({f"order_{k}":len(stage.groups) for k,stage in zip(block.orders,block.products)})
    return dict(inputs=shapes(p.inputs,n), outputs=shapes(p.outputs,n),
                contraction_batches=batches, node_projections=len(block.message.projections),
                neighbor_reductions=len(block.message.groups),
                node_lmax_in=p.input_cap, edge_lmax=p.edges, message_lmax=p.messages, density_lmax=p.density,
                node_lmax_out=p.output_cap, correlation=len(p.caps), product_lmax=p.caps,
                product_tree={str(k):v for k,v in p.tree.items()}, paths=paths,
                gate_splits=gate.sizes if gate else (),
                gate_types=[state_name(t) for t in p.gates], fusion=p.fusion, eqffn=p.eqffn,
                joint_norm=p.joint, joint_norm_eps=block.norm.eps if p.joint else None,
                path_radial=p.radial, direct_force=p.force, intermediate=intermediate,
                pruned=[dict(stage=s,path=r,reason=reason) for s,r,reason in p.dropped],
                dense_tensor_product_flops=flops,
                listed_tensor_bytes=size*sum(prod(x) for group in intermediate.values()
                                             for x in group.values()))


def legacy(model, block, index, n, e, size):
    cfg = model.cfg
    h = cfg.hidden_dim
    paths, dropped = {"message":[]}, []
    if cfg.use_parity:
        available = getattr(block, "state_order", STATES)
        natural = getattr(block, "natural_states", NATURAL)
        states = [t for t in available if cfg.parity_mode=="full" or t in natural]
        for r in getattr(block,"routes",ROUTES):
            a,p,b,c,q,op = r
            if (r in getattr(block,"masked_routes",()) or route_name(r) in block.typed_edge_mask
                    or (cfg.parity_mode=="natural" and ((a,p) not in natural or (c,q) not in natural))):
                dropped.append(dict(stage="message",path=r,reason="legacy mask"))
                continue
            paths["message"].append(dict(**describe(((a,p),(b,(-1)**b),(c,q))),op=op))
    else:
        states = [(0,1)] + ([(1,-1)] if cfg.use_L1 else []) + ([(2,1)] if cfg.use_L2 else [])
        for a,b,c,op in cfg.active_paths:
            if f"{a}_{b}_{c}_{op}" in block.coupling.path_weights:
                paths["message"].append(dict(l=[a,b,c],op=op))
    density = getattr(block,"density_update",None)
    for row in getattr(density,"paths",()):
        paths.setdefault(f"order_{row['degree']}",[]).append(row)
    higher = getattr(density,"higher",None)
    for (t,key,k), entries in getattr(higher,"outputs",{}).items():
        paths.setdefault(f"order_{k}",[]).extend(
            dict(inputs=[a,b],output=t,cg=key,slot=i) for a,b,i in entries)
    nodes = {state_name(t):[n,*([3]*t[0]),h] for t in states}
    messages = getattr(block, "message_order", states)
    buffers = {state_name(t):[e,*([3]*t[0] if t[0]<4 else [9]),h] for t in messages}
    return dict(inputs=nodes,outputs=nodes,edge_lmax=max((r["l"][1] for r in paths["message"]),default=0),
                paths=paths,pruned=dropped,intermediate={"messages":buffers,
                "density":{key:[n,*v[1:]] for key,v in buffers.items()}},
                listed_tensor_bytes=size*(sum(prod(v) for v in nodes.values()) +
                (e+n)*sum(prod(v[1:]) for v in buffers.values())),
                note="Registered legacy paths, including zero inputs. Higher-order slots precede symmetric reduction.")


def summary(model, n, e, size):
    if size is None:
        size = model.embedding.weight.element_size()
    if any(type(v)!=int or v<0 for v in (n,e,size)) or size==0:
        raise ValueError("require nonnegative node/edge counts and positive dtype_bytes")
    layers = []
    for i, block in enumerate(model.blocks):
        row = planned(block,n,e,size) if hasattr(block,"plan") else legacy(model,block,i,n,e,size)
        row.update(parameters=count(block),modules={k:count(v) for k,v in block.named_children()},
                   counts={k:len(v) for k,v in row["paths"].items()},pruned_count=len(row["pruned"]))
        layers.append(row)
    return dict(engine="planned" if model.cfg.layers is not None else "legacy", layers=layers,
                degree_norm=model.cfg.degree_norm, fixed_degree_scale=model.cfg.fixed_degree_scale,
                num_nodes=n,num_edges=e,dtype_bytes=size,parameters=count(model),
                geometry_init=[state_name(t) for t in model.geometry_init.keys]
                              if hasattr(model,"geometry_init") else model.cfg.geometric_preembedding,
                modules={k:count(v) for k,v in model.named_children()},
                parameter_breakdown={k:count(v) for k,v in model.named_modules() if k and count(v)},
                estimate="Listed logical tensors only. Dense CG counts use 2 FLOPs/MAC, exclude linear maps, gates, reductions and backward. Not peak memory.")
