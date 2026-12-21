"""Instance-scoped B1 displacement substitution for the pinned Gain package."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import MethodType
import inspect
import textwrap
import torch
from atombit.model import AtomBit
from atombit.multihead import MultiHeadAtomBit
from atombit.data import GraphBatch
from gain import Candidate as GainPredictor
from gain import _BoundGain

MODEL_SHA='6b210f5d4e6397087154e8d06b161e4cd0ac0dc53dfc683a16b02380bf23555d'
SOURCE='torch.matmul(data.shifts_int.unsqueeze(1).to(dtype=runtime_dtype), cell[data.batch[center]]).squeeze(1)'

def direct_b1(shifts,pos,cell):
    return shifts.to(pos.dtype) @ cell[0]

def displacement(data,center,cell,runtime_dtype):
    # Prediction validates GraphBatch before entering the model. Restrict this
    # narrower route further, including direct/manual calls with invalid indices.
    if (type(data) is GraphBatch and data.num_graphs==1 and type(data.num_graphs) is int
            and cell.shape==(1,3,3) and cell is data.cell
            and data.has_cell.shape==(1,) and data.has_cell.dtype==torch.bool
            and data.pos.ndim==2 and data.pos.shape[1]==3
            and cell.dtype==runtime_dtype==data.pos.dtype and runtime_dtype in (torch.float32,torch.float64)
            and center.ndim==1 and center.numel()>0 and data.batch.shape==(len(data.pos),)
            and data.shifts_int.shape==(center.numel(),3)
            and center.dtype==data.batch.dtype==data.shifts_int.dtype==torch.long
            and cell.device==data.pos.device==data.batch.device==center.device==data.shifts_int.device==data.has_cell.device
            and bool(data.has_cell[0] & (data.batch==0).all() & (center>=0).all() & (center<len(data.pos)).all())):
        return direct_b1(data.shifts_int,data.pos,cell)
    return torch.matmul(data.shifts_int.unsqueeze(1).to(dtype=runtime_dtype), cell[data.batch[center]]).squeeze(1)

def specialize():
    original=AtomBit.forward
    assert sha256(Path(inspect.getfile(original)).read_bytes()).hexdigest()==MODEL_SHA
    src=textwrap.dedent(inspect.getsource(original))
    assert src.count(SOURCE)==1
    scope=dict(original.__globals__,_direct_displacement=displacement)
    code=src.replace(SOURCE,'_direct_displacement(data,center,cell,runtime_dtype)')
    exec(compile(code,'<B1 AtomBit.forward>','exec',dont_inherit=False),scope)
    return scope['forward']

base_forward=specialize()

def forward(self,data,capture_weights=False,capture_descriptors=False,capture_les=False,*,head='spice'):
    if head!='omc':
        return MultiHeadAtomBit.forward(self,data,capture_weights,capture_descriptors,capture_les,head=head)
    self._validate_head(head)
    return base_forward(self,data,capture_weights,capture_descriptors,capture_les,
                        readout_overrides=self.omc_readouts,scale_shift_override=self.omc_scale_shift)

class Candidate(GainPredictor):
    @contextmanager
    def _scope(self,periodic):
        with super()._scope(periodic):
            owner=self.predictor.owner
            if (periodic and type(owner) is MultiHeadAtomBit and 'forward' not in vars(owner)
                    and all(isinstance(b.message,_BoundGain) for b in owner.blocks)):
                owner.forward=MethodType(forward,owner)
                try:
                    yield
                finally:
                    del owner.forward
            else:
                yield
