"""Explicit isolated native interface canary; no models, corpus, fit or qualification.

Run only against the requested preliminary native and matching isolated agent.
"""
import argparse
import hashlib
import json
from pathlib import Path

import antezero_sim as native
import computed
import numpy as np
import successor_actor as s
import torch
from antezero_agent.models.policy import Policy
from torch import nn


def actor_canary(expected_sha):
    binaries = list(Path(native.__file__).parent.glob('*.so'))
    assert len(binaries) == 1
    with binaries[0].open('rb') as f:
        sha = hashlib.file_digest(f, 'sha256').hexdigest()
    if sha != expected_sha:
        raise ValueError('not requested isolated native binary')
    torch.manual_seed(8)
    groups, width = native.balatro_obs_layout()
    model = Policy(groups, d=8, layers=1, heads=2).eval()
    model.computed = computed.Computed(model.d)
    model.computed.history = nn.Linear(s.CONTEXT_SIZE, model.d, bias=False)
    nn.init.zeros_(model.computed.history.weight)
    model.computed.successor_order = s.OrderAdapter()
    receipt = dict(version=s.VERSION, native=sha, limits=[5,20,24], actions=list(s.CANONICAL_ACTIONS),
                   selectors=list(s.CANONICAL_SELECTORS), action_table_sha=s.ACTION_TABLE_SHA, picks=24, flags=6,
                   context=s.context_schema(), context_columns=658, order_proposals=s.PROPOSALS, precision='fp32',
                   actor_zones=[list(x) for x in s.ZONE_LIMITS], reorder_mask=False, obs_hide_face_down=True,
                   relation_encoding=s.RELATION_ENCODING)
    s.validate_native(native,model.actions,model.sel_verbs,receipt,sha)
    s.validate_model_mapping(model)
    model = s.initialize_model(model,model.state_dict()).eval()
    pool = native.StartPool()
    sid = pool.add('seed CANARY1 deck b_red stake 8\nselect\n',[1])[0]
    core = native.BalatroCoreVecEnv(1,1,record=True,**s.exact_options({}))
    core.set_start(0,pool,sid,False)
    live = np.ones(1,np.uint8)
    data = (np.zeros((1,width),np.float32),np.zeros((1,44),np.float32),np.zeros((1,153),np.uint8),
            np.zeros((1,33,3),np.int32),np.zeros((1,32),np.int32))
    core.reset_active(np.array([1],np.uint64),live,*data)
    buf = s.Buffers(core,1)
    packet = buf.rows(live,[0])
    obs,sel,mask,spec,hctx = data
    size = int(packet.zone_counts[0,0])
    assert size > 5 and mask[0,s.HAND_ACTION] == 1
    np.testing.assert_array_equal(spec[0,s.HAND_SELECTOR],[size,size,(1<<size)-1])
    def run(*,forced=None,sample=False):
        with torch.no_grad():
            return s.actor(model,'cpu',*data,packet,forced=forced,sample=sample)
    for sample in (False,True):
        a,p,lp,_,_ = run(sample=sample)
        af,pf,lf,_,_ = run(forced=(a,p))
        assert torch.equal(a,af) and torch.equal(p,pf) and torch.equal(lp,lf)
        s.decision_disposition(mask,spec,hctx,packet.zone_counts,a.numpy().astype(np.int32),p.numpy().astype(np.int32))
    forced_a = np.array([s.HAND_ACTION],np.int32)
    forced_p = s.pad_macro(s.HAND_ACTION,reversed(range(size)))[None]
    a,p,lp,_,_ = run(forced=(torch.from_numpy(forced_a).long(),torch.from_numpy(forced_p).long()))
    assert torch.isfinite(lp).all() and np.array_equal(p.numpy(),forced_p)
    assert s.decision_disposition(mask,spec,hctx,packet.zone_counts,forced_a,forced_p) == ['action-choice']
    off,rows,cols = model.g['hand']
    before = obs[:,off:off+rows*cols].reshape(rows,cols)[:size,1:8].copy()
    flags = np.zeros((1,6),np.uint8)
    s.step_active(core,forced_a,forced_p,live,data,flags)
    assert not flags.any()
    after = obs[:,off:off+rows*cols].reshape(rows,cols)[:size,1:8]
    np.testing.assert_array_equal(after,before[::-1])
    packet = buf.rows(live,[0])
    assert not mask[0,s.HAND_ACTION] and mask[0,0]
    a2 = torch.tensor([0])
    p2 = torch.from_numpy(s.pad_macro(0,[0])[None]).long()
    _,_,lp2,_,_ = run(forced=(a2,p2))
    assert torch.isfinite(lp2).all()
    s.step_active(core,a2.numpy().astype(np.int32),p2.numpy().astype(np.int32),live,data,flags)
    assert not flags.any()
    return dict(status='PRELIMINARY-NOT-QUALIFIED',native=sha,full_held_order=size,
                exact_sample_greedy_forced=True,physical_order=True,play=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-sha',required=True)
    args = parser.parse_args()
    print(json.dumps(actor_canary(args.native_sha),sort_keys=True))
