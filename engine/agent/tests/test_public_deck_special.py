"""Pure public deck identity fixtures; no native game or model training."""
import torch
from antezero_agent.models.policy import (
    C_BASE,
    HAND_CENTERS,
    Policy,
    public_deck_special,
)


def row(rank,suit,bonus=0,edition=0,seal=0,center=C_BASE):
    f=torch.zeros(39)
    f[0],f[1],f[2],f[3],f[4],f[5]=1,center,rank,suit,edition,seal
    f[16]=(11 if rank==14 else min(rank,10))+bonus
    return f


def test_permanent_chip_bonus_suit_association_preserved():
    # A same-rank permanent buff belongs to a particular suit. Old ordinary
    # histogram is exactly equal across these public deck compositions.
    f=torch.stack((torch.stack((row(2,1,100),row(2,2))),
                   torch.stack((row(2,1),row(2,2,100)))))
    old=Policy.deck_counts(None,f)
    assert torch.equal(old[0],old[1])
    special=public_deck_special(f)
    assert special.tolist()==[[True,False],[False,True]]
    assert not torch.equal(f[0,special[0]],f[1,special[1]])
    # Histogram now counts only ordinary unmodified physical copies.
    corrected=Policy.deck_counts(None,f,keep=~special)
    assert not torch.equal(corrected[0],corrected[1])
    # Any canonical permutation of unseen rows yields same multiset.
    assert torch.equal(public_deck_special(f.flip(1)),special.flip(1))
    assert torch.equal(Policy.deck_counts(None,f.flip(1),keep=~special.flip(1)),corrected)


def test_nominal_face_ace_stone_and_public_modifiers():
    f=torch.stack([row(2,1),row(10,1),row(11,1),row(12,1),row(13,1),row(14,1),
                   row(14,1,1),row(2,1,edition=1),row(2,1,seal=1),
                   row(0,0,50,center=HAND_CENTERS["m_stone"]),torch.zeros(39)])
    assert public_deck_special(f).tolist()==[False]*6+[True]*4+[False]


def test_duplicate_pips_retain_public_copies_and_modifier_multiplicity():
    f=torch.stack((row(7,2),row(7,2),row(7,2,10),row(7,2,20),row(7,2,10,seal=2)))
    special=public_deck_special(f)
    assert special.tolist()==[False,False,True,True,True]
    assert f[special,16].tolist()==[17,27,17] and f[special,5].tolist()==[0,0,2]
    h=Policy.deck_counts(None,f[None],keep=(~special)[None])
    assert torch.equal(h[0,-2],torch.tensor(2/13))  # both truly ordinary exchangeable copies counted
