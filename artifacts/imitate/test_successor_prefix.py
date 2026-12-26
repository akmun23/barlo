"""Pure untrained ordered-prefix architecture tests; no games or weights."""

import torch
from successor_prefix import OrderedPrefix


def test_equal_card_features_distinct_physical_slot_and_prefix():
    prefix=OrderedPrefix(4,24)
    with torch.no_grad():
        prefix.ordinal.weight.zero_()
        prefix.ordinal.weight[0,0]=1
        prefix.ordinal.weight[1,1]=1
    token=torch.ones(2,4)
    state=prefix.start(token)
    first=torch.zeros(2,24,dtype=torch.bool)
    first[0,0]=first[1,1]=True
    second=first.flip(0)
    state=prefix.add(state,token,first,0)
    state=prefix.add(state,token,second,1)
    assert state[1][:,:2].tolist()==[[1.,2.],[2.,1.]]
    assert torch.equal(state[0][0],state[0][1])  # equal embedding/selected set
    assert not torch.equal(prefix.summary(state)[0],prefix.summary(state)[1])
    # The same next candidate keys can be ranked differently based on prefix.
    q=prefix.summary(state)
    keys=torch.tensor([[1.,-1.,0.,0.],[-1.,1.,0.,0.]])
    assert (q@keys.T).argmax(1).tolist()==[1,0]


def test_position_weighted_public_card_modifier_and_stop():
    prefix=OrderedPrefix(4,24)
    x=torch.eye(4)[:2]
    state=prefix.start(x)
    mark=torch.zeros(2,24,dtype=torch.bool)
    mark[0,0]=mark[1,1]=True
    state=prefix.add(state,x,mark,0)
    state=prefix.add(state,x.flip(0),mark.flip(0),1)
    assert not torch.equal(state[0][0],state[0][1])
    before=tuple(v.clone() for v in state)
    state=prefix.add(state,torch.full_like(x,99.),torch.zeros_like(mark),2)
    assert all(torch.equal(a,b) for a,b in zip(before,state,strict=True))
    prefix.summary(state).square().sum().backward()
    assert prefix.position.grad.abs().sum()>0 and prefix.ordinal.weight.grad.abs().sum()>0


def test_full_width_order_prefix_is_injective():
    # Exact ordinal bookkeeping, including full 24-card held reorder.
    prefix=OrderedPrefix(3,24)
    token=torch.ones(2,3)
    state=prefix.start(token)
    for i in range(24):
        mark=torch.zeros(2,24,dtype=torch.bool)
        mark[0,i]=mark[1,23-i]=True
        state=prefix.add(state,token,mark,i)
    assert torch.equal(state[1][0],torch.arange(1,25,dtype=torch.float32))
    assert torch.equal(state[1][1],state[1][0].flip(0))
    assert not torch.equal(state[1][0],state[1][1])
