from dataclasses import replace
import json
import tempfile
import unittest
from pathlib import Path

import torch
from atombit import AtomBit, AtomBitConfig
from atombit.coupling_plan import generate_paths, SCALAR, natural
from atombit.checkpoint import save_checkpoint, load_checkpoint
from atombit.multihead import MultiHeadAtomBit
from atombit.prediction import predict
from tests._support import ROOT, batch

DIR = ROOT / "configs/coupling"


def model(options):
    cfg = (AtomBitConfig.from_yaml(DIR/options) if isinstance(options,str)
           else AtomBitConfig.from_dict({"hidden_dim":8, **options}))
    net = AtomBit(cfg).double()
    # Historical readouts and gates initialize to constants. Exercise real derivatives.
    with torch.no_grad():
        for block in net.blocks:
            block.readout[-1].weight.normal_(std=.2)
            if block.message.gate is not None:
                block.message.gate.head[-1].weight.normal_(std=.1)
    return net


class Plans(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(918)

    def test_eqffn_default_matches_d(self):
        for parity in ("natural", "full"):
            with self.subTest(parity=parity):
                raw = {"hidden_dim":8, "parity_mode":parity,
                       "layers":[{"node_lmax_out":2}, {"node_lmax_out":0}]}
                torch.manual_seed(921)
                default = AtomBit(AtomBitConfig.from_dict(raw))
                self.assertNotIn("eqffn", raw["layers"][0])
                for layer, mode in zip(raw["layers"], ("gated", "scalar")):
                    layer["eqffn"] = mode
                torch.manual_seed(921)
                explicit = AtomBit(AtomBitConfig.from_dict(raw))
                self.assertEqual(default.cfg.to_dict(), explicit.cfg.to_dict())
                torch.testing.assert_close(default.state_dict(), explicit.state_dict(), rtol=0, atol=0)
                self.assertTrue(default.blocks[0].eqffn.gates)
                self.assertFalse(default.blocks[1].eqffn.gates)
                rows = default.get_coupling_summary()["layers"]
                self.assertEqual([r["eqffn"] for r in rows], ["gated","scalar"])
                for block in default.blocks:
                    for down in block.eqffn.down.values():
                        self.assertEqual(down.weight.count_nonzero().item(), 0)

    def test_eqffn_layer_overrides(self):
        self.assertEqual(AtomBitConfig(layers=[{}]).layers[0]["eqffn"], "scalar")
        cfg = AtomBitConfig(layers=[{}, {}, {"eqffn":"off"}, {"eqffn":"linear"}])
        self.assertEqual([r["eqffn"] for r in cfg.layers], ["gated","gated","off","linear"])
        with self.assertRaisesRegex(ValueError, "eqffn"):
            AtomBitConfig(layers=[{"eqffn":"bad"}])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"settings.yaml"
            p.write_text('model:\n  layers: [{eqffn: "off"}, {}]\n', encoding="utf8")
            self.assertEqual([r["eqffn"] for r in AtomBitConfig.from_yaml(p).layers], ["off","scalar"])

    def test_eqffn_old_checkpoints_keep_missing_layers_off(self):
        for modes in (("off","off"), ("gated","off")):
            net = model({"layers":[{"eqffn":m} for m in modes]})
            with tempfile.TemporaryDirectory() as d:
                p = Path(d)/"old.pt"
                save_checkpoint(p,net)
                old = torch.load(p,weights_only=True)
                for layer in old["model_config"]["layers"]:
                    if layer["eqffn"] == "off":
                        del layer["eqffn"]
                torch.save(old,p)
                restored,_ = load_checkpoint(p, strict=True)
                self.assertEqual(restored.cfg.to_dict(),net.cfg.to_dict())
                torch.testing.assert_close(restored(batch()),net(batch()),rtol=0,atol=0)
                cfg = AtomBitConfig.from_dict(old["model_config"])
                owner = MultiHeadAtomBit(cfg)
                owner.load_state_dict(MultiHeadAtomBit(net.cfg).state_dict(), strict=True)
                self.assertEqual([b.plan.eqffn for b in owner.blocks],list(modes))

    def test_enumeration(self):
        self.assertEqual(len(generate_paths(2,2,2)),11)
        self.assertEqual(len(generate_paths(2,2,2,full=True)),15)
        self.assertEqual(len(generate_paths(2,4,4)),23)
        self.assertIn((2,1,1),generate_paths(2,2,2))
        self.assertNotIn((2,1,1),generate_paths(2,2,2,identical=True))
        self.assertNotIn((1,2,1),generate_paths(2,2,2,identical=True,
                         rule={"exclude":[[2,1,1]]}))

    def test_pruning(self):
        net = model("manual.yaml")
        p,q = [b.plan for b in net.blocks]
        self.assertEqual(len(p.routes[1]),6)
        self.assertEqual(q.available[1],(SCALAR,natural(1),natural(4)))
        self.assertIn((SCALAR,natural(4),natural(4)),q.routes[1])
        self.assertEqual(q.gates,(SCALAR,natural(1)))
        self.assertEqual(set(q.outputs),{SCALAR})
        self.assertEqual(net.blocks[1].message.gate.features,64)
        self.assertTrue(q.dropped)
        self.assertEqual(net.angles.maximum,4)

    def test_dependencies(self):
        layer = {"edge_lmax":0,"node_lmax_out":0}
        cfg = {"layers":[{"edge_lmax":3},layer], "use_gating":False, "block_joint_norm":False}
        self.assertEqual(len(model(cfg).blocks[0].plan.outputs),1)
        layer["joint_norm"] = True
        self.assertEqual(len(model(cfg).blocks[0].plan.outputs),4)
        layer["joint_norm"] = False
        layer["gate"] = {"enabled":True}
        self.assertEqual(len(model(cfg).blocks[0].plan.outputs),4)
        layer["node_lmax_in"] = 1
        self.assertEqual(len(model(cfg).blocks[0].plan.outputs),2)
        net = model({"layers":[{}],"use_direct_force":True})
        self.assertEqual(net(batch())["force"].shape,(5,3))
        self.assertIn(natural(1),net.blocks[0].plan.outputs)
        self.assertNotIn(natural(2),net.blocks[0].plan.outputs)

    def test_illegal(self):
        for row in ({"edge_lmax":-1},{"density_channels":[1,0,3]},
                    {"node_channels":[1]},{"product_lmax":[0]},
                    {"product_tree":{2:[2,0]}},{"bad":1},
                    {"message_coupling":{"mode":"manual","include":[[1,1,1]]},"node_lmax_in":1},
                    {"message_coupling":{"mode":"manual","include":[[0,2,0]]}},
                    {"gate":{"lmax":-1}},{"correlation":0},{"gate":{"foo":True}}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                model({"layers":[row]})
        for key,val in (("message_coupling",[]),("product_tree",{"3":[1,1]}),
                        ("num_layers",2),("geometry_init",{"channels":[17]})):
            with self.assertRaises(ValueError):
                model({"layers":[{}],key:val})

    def test_all_examples_gradients_checkpoint(self):
        for path in sorted(DIR.glob("*.yaml")):
            with self.subTest(path=path.name):
                net = model(path.name)
                data = batch()
                info = net.get_coupling_summary(5,12)
                json.dumps(info)
                self.assertEqual(info["parameters"],sum(p.numel() for p in net.parameters()))
                result = predict(net,data,stress=True,create_graph=True)
                loss = sum(result[k].square().mean() for k in ("energy","forces","stress"))
                loss.backward()
                for key,p in net.named_parameters():
                    if key!="atomic_ref.weight":
                        self.assertIsNotNone(p.grad,key)
                        self.assertTrue(torch.isfinite(p.grad).all(),key)
                self.assertGreater(result["forces"].abs().max().item(),1e-10)
                with tempfile.TemporaryDirectory() as d:
                    file = Path(d)/"model.pt"
                    save_checkpoint(file,net)
                    copy,_ = load_checkpoint(file)
                    self.assertEqual(net.cfg.to_dict(),copy.cfg.to_dict())
                    torch.testing.assert_close(copy(data),net(data),atol=0,rtol=0)

    def test_symmetry(self):
        for file in ("manual.yaml","full-geo.yaml"):
            net = model(file)
            data = batch()
            ref = predict(net,data,stress=True)
            q = data.pos.new_tensor([[-2,2,1],[2,1,2],[1,2,-2]])/3
            for r in (q,-q):
                rotated = replace(data,pos=data.pos@r.T,cell=data.cell@r.T)
                other = predict(net,rotated,stress=True)
                for a,b in ((ref["energy"],other["energy"]),
                            (ref["forces"]@r.T,other["forces"]),
                            (r@ref["stress"]@r.T,other["stress"])):
                    torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-9)
            perm = torch.tensor([1,0,3,4,2])
            new = replace(data,z=data.z[perm],pos=data.pos[perm],
                          edge_index=perm.argsort()[data.edge_index])
            other = predict(net,new,stress=True)
            torch.testing.assert_close(other["energy"],ref["energy"])
            torch.testing.assert_close(other["forces"],ref["forces"][perm])

    def test_rank4_gate_and_geo(self):
        net = model("full-geo.yaml")
        a,b = net.blocks
        self.assertEqual(a.message.gate.features,2*(16+12+8+6+4))
        self.assertIn((3,1),b.plan.gates)
        self.assertEqual(a.plan.tree[4],(2,2))
        self.assertEqual(b.plan.tree[4],(3,1))
        net(batch(),capture_descriptors=True)
        self.assertEqual(net.initial_descriptors["l4_even"].shape,(5,9,4))
        self.assertGreater(net.initial_descriptors["l4_even"].abs().max().item(),0)
        self.assertFalse(any(dims["l"] in ([2,2,2],[3,3,2])
                         for dims in net.get_coupling_summary()["layers"][1]["paths"]["message"]))

    def test_amp_and_compile(self):
        net = model("manual.yaml").float()
        data = batch(torch.float32)
        with torch.autocast("cpu",dtype=torch.bfloat16):
            loss = net(data).square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        compiled = torch.compile(net,backend="eager",fullgraph=True)
        torch.testing.assert_close(compiled(data),net(data))

    def test_multihead(self):
        net = MultiHeadAtomBit(AtomBitConfig.from_yaml(DIR/"manual.yaml")).double()
        torch.testing.assert_close(net.for_head("spice")(batch()),net.for_head("omc")(batch()))

    def test_high_rank_only(self):
        net = model({"layers":[{"edge_lmax":4,"node_lmax_out":0,
                  "message_coupling":{"mode":"manual","include":[[0,4,4]]},
                  "product_lmax":[4,0]}]})
        self.assertEqual(net.blocks[0].plan.available[1],(natural(4),))
        self.assertGreater(predict(net,batch())["forces"].abs().max().item(),0)
        data = batch()
        empty = replace(data,edge_index=data.edge_index[:,:0],shifts_int=data.shifts_int[:0])
        self.assertTrue(torch.isfinite(net(empty)).all())

    def test_intermediate_o3_and_gate_invariance(self):
        from atombit.internal_lmax4 import cg
        net = model("full-geo.yaml")
        data = batch()
        probes = []
        def tap(module, args, out):
            probes.append(out)
        handles = [net.geometry_init.register_forward_hook(tap)]
        for b in net.blocks:
            handles.append(b.message.gate.register_forward_hook(tap))
            handles.append(b.message.register_forward_hook(tap))
            handles.extend(op.register_forward_hook(tap) for op in b.products)
        with torch.no_grad():
            net(data)
            reference = probes.copy()
            q = data.pos.new_tensor([[-2,2,1],[2,1,2],[1,2,-2]])/3
            for r in (q,-q):
                probes.clear()
                net(replace(data,pos=data.pos@r.T,cell=data.cell@r.T))
                d = [r.new_ones(1,1),r]
                for l in range(2,5):
                    c = cg(l-1,1,l).flatten(1)
                    d.append(c@torch.kron(d[-1].contiguous(),r.contiguous())@c.T)
                for src,dst in zip(reference,probes):
                    if isinstance(src,dict):
                        for (l,p),x in src.items():
                            sign = r.det() if p != (-1)**l else 1
                            torch.testing.assert_close(sign*(d[l]@x),dst[l,p],rtol=1e-9,atol=1e-11)
                    else:
                        torch.testing.assert_close(src,dst,rtol=1e-9,atol=1e-11)
        for h in handles:
            h.remove()

    def test_yaml_training(self):
        import yaml
        from atombit.data import write_dataset
        from atombit.cli import train_command
        from tests._support import graph
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sample = replace(graph(1),energy=1.,energy_mask=True,e0_identity="fixture")
            write_dataset(root/"dataset.json",[sample])
            config = dict(model=str(DIR/"manual.yaml"),dataset_manifest="dataset.json",
                          output_dir="train",training=dict(steps=2,force_weight=0.,stress_weight=0.))
            path = root/"train.yaml"
            path.write_text(yaml.safe_dump(config),encoding="utf8")
            self.assertEqual(train_command(path)["step"],2)
            config.pop("model")
            config.update(resume_checkpoint="train/checkpoint.pt",output_dir="resume")
            config["training"]["steps"]=3
            path.write_text(yaml.safe_dump(config),encoding="utf8")
            self.assertEqual(train_command(path)["steps_executed"],1)

    def test_shared_mask_and_defaults(self):
        cfg = AtomBitConfig(layers=[{},{}],message_coupling={"exclude":[[2,2,2]]})
        self.assertEqual(cfg.parity_mode,"natural")
        self.assertEqual(cfg.num_layers,2)
        net = AtomBit(cfg)
        for layer in net.get_coupling_summary()["layers"]:
            self.assertNotIn([2,2,2],[r["l"] for r in layer["paths"]["message"]])
        self.assertEqual(AtomBitConfig().num_layers,4)
        self.assertEqual(AtomBitConfig().parity_mode,"full")
        self.assertEqual(cfg.degree_norm, "smooth_rms")
        self.assertIsNone(cfg.fixed_degree_scale)
        self.assertTrue(all(b.norm.joint and b.norm.eps == 1e-6 for b in net.blocks))
        self.assertEqual(AtomBitConfig().degree_norm, "hard")
        self.assertFalse(AtomBitConfig().block_joint_norm)
        self.assertNotIn("joint_norm_eps", AtomBitConfig().to_dict())

    def test_neighbor_normalization_and_gradient(self):
        c = torch.tensor([0, 0, 1])
        w = torch.tensor([.7,.5,.2], dtype=torch.float64, requires_grad=True)
        for opts in ({}, {"degree_norm":"hard"}, {"fixed_degree_scale":.23}):
            net = model({"layers":[{}], **opts})
            d = net._compute_inv_sqrt_degree(c,w,3,dtype=w.dtype,device=w.device)
            if not opts:
                expected = torch.stack([(1+w[:2].square().sum()).rsqrt(),
                                        (1+w[2].square()).rsqrt(), w.new_tensor(1.)])
                torch.testing.assert_close(torch.autograd.grad(d.sum(),w)[0], -w*d[c]**3)
            elif "degree_norm" in opts:
                expected = w.new_tensor([2**-.5,1,1])
            else:
                expected = w.new_full((3,),.23)
            torch.testing.assert_close(d,expected)

    def test_joint_eps_and_layer_overrides(self):
        net = model({"geometry_init":{"lmax":2,"channels":[8,6,3]},
                     "joint_norm_eps":3e-6, "layers":[{"joint_norm_eps":2e-5},
                     {"joint_norm":False},{}]})
        info = net.get_coupling_summary()
        self.assertEqual([b["joint_norm_eps"] for b in info["layers"]],[2e-5,None,3e-6])
        self.assertEqual(info["degree_norm"],"smooth_rms")
        b = net.blocks[0]
        h = {t:torch.randn(3,2*t[0]+1,w,dtype=torch.float64)*.002 for t,w in b.plan.inputs.items()}
        v = dict(h)
        v[SCALAR] = h[SCALAR]-h[SCALAR].mean(-1,keepdim=True)
        s = torch.stack([x.square().flatten(1).mean(1) for x in v.values()]).mean(0)
        for t,y in b.norm(h).items():
            torch.testing.assert_close(y,v[t]/torch.sqrt(s[:,None,None]+2e-5))
        self.assertEqual(model({"layers":[{}],"norm_unified_eps":True}).blocks[0].norm.eps,1e-5)
        for bad in (0,-1,False,None,"bad",float("inf")):
            for cfg in ({"layers":[{}],"joint_norm_eps":bad},{"layers":[{"joint_norm_eps":bad}]}):
                with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                    AtomBitConfig.from_dict(cfg)

    def test_planned_checkpoint_before_eps_field(self):
        with tempfile.TemporaryDirectory() as d:
            for joint in (True,False):
                net = model({"layers":[{},{}], "degree_norm":"hard", "block_joint_norm":joint,
                             "joint_norm_eps":1e-5})
                p = Path(d)/f"old-{joint}.pt"
                save_checkpoint(p,net)
                record = torch.load(p,weights_only=True)
                record["model_config"].pop("joint_norm_eps")
                torch.save(record,p)
                loaded,_ = load_checkpoint(p)
                self.assertEqual(loaded.cfg.to_dict(),net.cfg.to_dict())
                ref = predict(net,batch(),stress=True)
                actual = predict(loaded,batch(),stress=True)
                for key in ("energy","forces","stress"):
                    torch.testing.assert_close(actual[key],ref[key],rtol=0,atol=0)

    def test_independent_limits_and_path_fusion(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"eps.yaml"
            path.write_text("model:\n  joint_norm_eps: 2e-6\n  layers: [{}]\n",encoding="utf8")
            self.assertEqual(AtomBitConfig.from_yaml(path).joint_norm_eps,2e-6)
        net = model({"layers":[{"edge_lmax":4,"message_lmax":3,"density_lmax":2,
                                "node_lmax_out":2,"path_fusion":"off"},
                               {"gate":{"lmax":1},"path_fusion":"route"},
                               {"path_fusion":"route_gate"}]})
        a,b,c = net.blocks
        self.assertEqual((a.plan.edges,a.plan.messages,a.plan.density),(4,3,2))
        self.assertFalse(a.message.keep)
        self.assertEqual(b.plan.gates,(SCALAR,natural(1)))
        self.assertTrue(b.message.keep and not b.message.independent)
        self.assertEqual(len(b.message.gate.sizes),len(b.message.types))
        self.assertTrue(c.message.keep and c.message.independent)
        self.assertEqual(len(c.message.gate.sizes),len(c.message.routes))
        self.assertTrue(torch.isfinite(net(batch())).all())

    def test_conservative_derivatives(self):
        net = model("four-layer.yaml")
        data = batch()
        actual = predict(net,data,stress=True)
        eps = 1e-5
        delta = torch.zeros_like(data.pos)
        delta[1,0] = eps
        fp = net(replace(data,pos=data.pos+delta))
        fm = net(replace(data,pos=data.pos-delta))
        torch.testing.assert_close((fm-fp).sum()/(2*eps),actual["forces"][1,0],rtol=1e-5,atol=1e-8)
        def strained(scale):
            return net(replace(data,pos=data.pos*scale,cell=data.cell*scale)).sum()
        trace = actual["stress"].diagonal(dim1=1,dim2=2).sum(1)
        expected = (trace*data.cell.det().abs()).sum()
        torch.testing.assert_close((strained(1+eps)-strained(1-eps))/(2*eps),expected,rtol=1e-5,atol=1e-8)

    def test_optional_fifth_order(self):
        from importlib.util import find_spec
        if find_spec("e3nn") is None:
            self.skipTest("install high-l for l>4")
        net = model({"layers":[{"edge_lmax":5,"node_lmax_out":0,
            "message_coupling":{"mode":"manual","include":[[0,5,5]]},
            "product_lmax":[5,0]}]})
        data = batch()
        q = data.pos.new_tensor([[-2,2,1],[2,1,2],[1,2,-2]])/3
        target = predict(net,data)["forces"]@q.T
        actual = predict(net,replace(data,pos=data.pos@q.T,cell=data.cell@q.T))["forces"]
        self.assertGreater(target.abs().max().item(),0)
        torch.testing.assert_close(actual,target,rtol=1e-9,atol=1e-11)

    def test_general_high_orders(self):
        net = model("general.yaml")
        self.assertEqual(net.geometry_init.keys,tuple(natural(i) for i in range(1,7)))
        for b in net.blocks:
            self.assertEqual((b.plan.edges,b.plan.messages,b.plan.density),(6,6,6))
            self.assertEqual(b.plan.caps,(6,6,6))
            self.assertEqual(b.message.gate.features,2*7*16)
            self.assertIn(natural(6), b.plan.available[1])
        self.assertIn(natural(6),net.blocks[0].plan.outputs)
        self.assertEqual(set(net.blocks[1].plan.outputs),{SCALAR})
        data = batch()
        q = data.pos.new_tensor([[-2,2,1],[2,1,2],[1,2,-2]])/3
        ref = predict(net,data,stress=True)
        for r in (q,-q):
            got = predict(net,replace(data,pos=data.pos@r.T,cell=data.cell@r.T),stress=True)
            for k,v in (("energy",ref["energy"]), ("forces",ref["forces"]@r.T),
                        ("stress",r@ref["stress"]@r.T)):
                torch.testing.assert_close(got[k],v,atol=1e-10,rtol=1e-8)

    def test_batched_routes(self):
        net = model("natural-geo.yaml")
        info = net.get_coupling_summary()["layers"]
        self.assertEqual([x["counts"]["message"] for x in info], [23,23])
        self.assertEqual([x["contraction_batches"] for x in info], [
            {"message":5,"order_2":15,"order_3":19},
            {"message":5,"order_2":15,"order_3":5}])
        for row in info:
            self.assertEqual((row["node_projections"],row["neighbor_reductions"]), (3,5))
        data = batch()
        empty = replace(data,edge_index=data.edge_index[:,:0],shifts_int=data.shifts_int[:0])
        self.assertTrue(torch.isfinite(net(empty)).all())
        self.assertFalse(any("angular" in k or "packed_" in k for k in net.state_dict()))

    def test_message_matches_individual_routes(self):
        for fusion in ("off","route","route_gate"):
            net = model(dict(geometry_init=True, parity_mode="full", edge_lmax=2,
                layers=[dict(path_fusion=fusion, density_channels=[3,5,4], node_lmax_out=0)]))
            block = net.blocks[0]
            msg = block.message
            with torch.no_grad():
                msg.path.network[-1].weight.normal_(std=.2)
                msg.path.network[-1].bias.normal_(std=.1)
            direction = torch.nn.functional.normalize(torch.randn(7,3,dtype=torch.double))
            angles = net.angles(direction)
            h = {t:torch.randn(4,2*t[0]+1,w,dtype=torch.double) for t,w in block.plan.inputs.items()}
            raw = torch.randn(7,net.cfg.num_rbf,dtype=torch.double)
            radial = torch.randn(7,net.cfg.hidden_dim,dtype=torch.double)
            c = torch.tensor([0,0,1,1,2,3,3])
            j = torch.tensor([1,2,2,0,1,2,1])
            scale = torch.rand(4,dtype=torch.double)
            actual = msg(h,c,j,angles,radial,raw,scale,block.kernel,True)
            gates, path = msg.gate(h,angles,c,j,raw), msg.path(raw)
            for s,ids in enumerate(msg.groups):
                values = []
                for i in ids:
                    x,y,z = msg.routes[i]
                    w = msg.widths[i]
                    edge = angles[y[0]][:,:,None]*msg.radials[str(w)](radial)[:,None,:]
                    v = block.kernel(msg.keys[i],msg.weights[i](h[x])[j],edge)/w**.5
                    v = v*path[:,i,None,None]
                    torch.testing.assert_close(msg.path_messages_captured[i],v)
                    v = v*gates[i if msg.independent else s][:,None,:]
                    values.append(v.new_zeros((4,*v.shape[1:])).index_add(0,c,v))
                rho = torch.cat(values,-1) if msg.keep else sum(values)
                torch.testing.assert_close(actual[z],msg.pre[s](rho*scale[:,None,None]))

    def test_product_groups_match_individual_contractions(self):
        net = model("full-geo.yaml")
        for b in net.blocks:
            for stage in b.products:
                cache = {}
                for (k,t,w),op in zip(stage.sources,stage.adapters):
                    width = getattr(op,"in_features",w)
                    cache.setdefault(k,{})[t] = torch.randn(3,2*t[0]+1,width,dtype=torch.double,
                                                            requires_grad=True)
                actual = stage(cache,b.kernel)
                parts = [op(cache[k][t]) for (k,t,_),op in zip(stage.sources,stage.adapters)]
                expected = {}
                for i,(a,c) in enumerate(stage.pairs):
                    z = stage.routes[i][2]
                    v = b.kernel(stage.keys[i],parts[a],parts[c])*stage.weights[i]*stage.factors[i]
                    expected[z] = expected.get(z,0)+v
                torch.testing.assert_close(actual,expected)
                inputs = [v for d in cache.values() for v in d.values()] + list(stage.parameters())
                def gradients(rows):
                    return torch.autograd.grad(sum(v.square().sum() for v in rows.values()),inputs)
                torch.testing.assert_close(gradients(actual),gradients(expected))

    def test_global_limits_and_overrides(self):
        for k,v in (("edge_lmax",-1),("correlation",0),("edge_lmax",False)):
            with self.assertRaises(ValueError):
                AtomBitConfig.from_dict({"layers":[{"edge_lmax":1,"correlation":2}],k:v})
        for parity in ("natural","full"):
            cfg = AtomBitConfig(edge_lmax=8,correlation=5,parity_mode=parity,geometry_init=True,
                                 layers=[{"node_lmax_out":2},
                                         {"edge_lmax":3,"node_lmax_out":0,"correlation":2}])
            (a,b),_ = cfg._execution_plan
            self.assertEqual((a.input_cap,a.edges,a.caps),(8,8,(8,)*5))
            self.assertIn((natural(8),natural(8),SCALAR),a.routes[2])
            self.assertEqual((b.input_cap,b.edges,b.caps),(2,3,(3,3)))
            self.assertEqual(AtomBitConfig.from_dict(cfg.to_dict()).to_dict(),cfg.to_dict())

    def test_mixed_width_high_rank_and_fifth_product(self):
        opts = dict(edge_lmax=7,correlation=5,parity_mode="full",geometry_init={"lmax":2},
                    layers=[dict(node_lmax_out=0,density_channels=[4,3,3,2,2,2,2,2],
                        message_coupling={"mode":"manual","include":[[0,7,7],[0,0,0],[1,7,7]]},
                        product_lmax=[7,2,1,1,0],product_tree={5:[3,2]})])
        net = model(opts)
        b = net.blocks[0]
        self.assertIn((7,1),b.plan.available[1])
        self.assertIn((7,-1),b.plan.available[1])
        self.assertEqual(b.plan.tree[5],(3,2))
        self.assertIn(5,b.orders)
        net(batch()).sum().backward()
        for op in b.message.weights:
            self.assertTrue(torch.isfinite(op.weight.grad).all())
            self.assertGreater(op.weight.grad.abs().max().item(),0)

    def test_legacy_mixed_precision_cross(self):
        from atombit.parity import product
        x = torch.randn(6,3,4,dtype=torch.bfloat16,requires_grad=True)
        y = torch.randn(6,3,3,4,dtype=torch.float32,requires_grad=True)
        value = product(x,y,1,2,2)
        torch.testing.assert_close(value,product(x.float(),y,1,2,2))
        value.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all())
