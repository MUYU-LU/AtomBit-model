"""Synchronous data parallelism with Gloo CPU staging for shared CUDA devices.

Complete higher-order force-loss backward locally before reducing parameter
gradients. No NCCL communicator and no autograd reducer hooks are installed.
"""
import torch
import torch.distributed as dist


def broadcast_model(model):
    for value in model.state_dict().values():
        cpu = value.detach().cpu().contiguous()
        dist.broadcast(cpu, src=0)
        value.copy_(cpu.to(value.device))


def global_denominators(structures, force_components):
    counts = torch.tensor([structures, force_components], dtype=torch.float64)
    dist.all_reduce(counts)
    if bool((counts <= 0).any()):
        raise ValueError('empty global supervised batch')
    return counts.tolist()


def synchronize_gradients(model, bucket_elements=1048576):
    """Average fully computed gradients; identical fixed parameter order on ranks.

    Unused-on-all parameters retain grad=None (Adam must not decay them).
    Nonfinite gradients reject the entire group before an optimizer step.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    used = torch.tensor([int(p.grad is not None) for p in params], dtype=torch.int64)
    dist.all_reduce(used)
    finite = torch.tensor(int(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in params)))
    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not finite.item():
        raise FloatingPointError('nonfinite parameter gradient on a rank')
    active = [p for p,n in zip(params, used.tolist()) if n]
    bucket = []; size = 0
    def reduce(values):
        flat = torch.cat([(p.grad.detach() if p.grad is not None else torch.zeros_like(p)).reshape(-1).cpu() for p in values])
        dist.all_reduce(flat)
        flat.div_(dist.get_world_size())
        offset = 0
        for p in values:
            p.grad = flat[offset:offset+p.numel()].reshape_as(p).to(p.device)
            offset += p.numel()
    for p in active:
        if bucket and size+p.numel() > bucket_elements:
            reduce(bucket); bucket=[]; size=0
        bucket.append(p);size+=p.numel()
    if bucket:
        reduce(bucket)


def weighted_ef_loss(prediction, batch, valid_structures, energy_weight, force_weight):
    """Global mean E/N squared and mean F-component squared with padding masked."""
    mask = valid_structures.to(batch.pos.dtype)
    atom_mask = mask[batch.batch]
    nstructures, ncomponents = global_denominators(int(mask.sum().item()), int(atom_mask.sum().item())*3)
    e = ((prediction['energy'].reshape(-1)-batch.energy)/batch.natoms).square()
    f = (prediction['forces']-batch.forces).square()
    world = dist.get_world_size()
    return energy_weight*(e*mask).sum()*world/nstructures + force_weight*(f*atom_mask[:,None]).sum()*world/ncomponents


def epoch_batches(size, epoch, seed, rank, world=4, local_batch=32):
    """One deterministic global permutation; pad only final batch with zero weight.

    Every real structure appears exactly once per epoch. All ranks execute the
    same number of updates and 32 graph slots; effective final batch may be <128.
    """
    if size <= 0:
        raise ValueError('empty training split')
    generator = torch.Generator(device='cpu').manual_seed(seed+epoch)
    order = torch.randperm(size, generator=generator).tolist()
    global_batch = world*local_batch
    for start in range(0,size,global_batch):
        ids = order[start:start+global_batch]
        valid = [True]*len(ids)
        missing = global_batch-len(ids)
        ids += [order[0]]*missing;valid += [False]*missing
        offset=rank*local_batch
        yield ids[offset:offset+local_batch], valid[offset:offset+local_batch]
