//! Hand-calculated rule fixtures, independent of previews and prior labels.
//! Synthetic boards are explicit; no historical dataset or hidden input is used.

use sim::data::{Back, BlindKind, Enhancement, HandType, Joker, Rank, Seal};
use sim::card::Sticker;
use sim::inject::Inject;
use sim::{Action, CardMask, Game, Stake};

fn hand(back: Back, jokers: &[Joker]) -> Game {
    let mut g = Game::new_run("RULES", back, Stake::Gold);
    for &j in jokers {
        g.inject(Inject::joker(j));
    }
    g.step(Action::SelectBlind).expect("first blind");
    // All remaining cards are plain twos, avoiding accidental held-King effects.
    for c in &mut g.areas.hand.cards {
        c.rank = Rank::Two;
    }
    g.areas.hand.cards[0].rank = Rank::Ace;
    // Keep the blind active after every scoring fixture, even if the score
    // would clear the original small blind.
    g.blind.chips = 100_000.0;
    g
}

fn score(mut g: Game, wanted: f64) {
    g.step(Action::Play(CardMask::first(1))).expect("single scoring card");
    assert_eq!(g.run.last_hand_score, wanted);
    assert_eq!(g.round.chips, wanted);
}

#[test]
fn joker_flat_mult_and_xmult_are_order_sensitive() {
    // Level 1 High Card = 5 chips + Ace 11, base mult 1.
    // Joker gives +4; Cavendish gives ×3.
    score(hand(Back::Red, &[Joker::Joker, Joker::Cavendish]), 240.0); // 16*(1+4)*3
    score(hand(Back::Red, &[Joker::Cavendish, Joker::Joker]), 112.0); // 16*(1*3+4)
}

#[test]
fn photograph_chad_and_red_seal_multiply_at_every_trigger() {
    let mut g = hand(Back::Red, &[Joker::Photograph, Joker::HangingChad]);
    g.areas.hand.cards[0].rank = Rank::King;
    g.areas.hand.cards[0].seal = Some(Seal::Red);
    // Initial scoring plus Chad's two repetitions and the Red Seal's one:
    // 4*10 chips + base 5; Photograph ×2 on all four, base mult 1.
    score(g, 720.0); // (5+4*10)*2^4
}

#[test]
fn blueprint_chain_and_blueprint_brainstorm_cycle() {
    // Two Blueprints copy the +4 Joker directly/through the next Blueprint:
    // 1+4+4+4=13, multiplied by High Card Ace's 16 chips.
    score(hand(Back::Red, &[Joker::Blueprint, Joker::Blueprint, Joker::Joker]), 208.0);
    // Blueprint copies its right Brainstorm; Brainstorm copies leftmost Blueprint.
    // The closed cycle has no effect-producing Joker and adds no multiplier.
    score(hand(Back::Red, &[Joker::Blueprint, Joker::Brainstorm]), 16.0);
}

#[test]
fn steel_baron_mime_repeat_held_card_effects() {
    let mut g = hand(Back::Red, &[Joker::Baron, Joker::Mime]);
    g.areas.hand.cards[1].rank = Rank::King;
    g.areas.hand.cards[1].enhancement = Enhancement::Steel;
    // Held steel yields ×1.5, Baron yields ×1.5, Mime repeats both once.
    score(g, 81.0); // 16*(1.5^4)
}

#[test]
fn plasma_flint_and_arm_order_of_score_transforms() {
    // Plasma balances final chips/mult: (16+1)/2 rounded down = 8, 8*8.
    score(hand(Back::Plasma, &[]), 64.0);
    // Flint halves and rounds base 5 chips → 3 and base 1 mult → 1,
    // before Ace adds its unhalved 11 chips.
    let mut flint = hand(Back::Red, &[]);
    flint.blind.kind = Some(BlindKind::Flint);
    score(flint, 14.0);
    // Arm lowers level-2 High Card (15 chips, 2 mult) to level 1
    // before scoring, so the Ace again scores 16.
    let mut arm = hand(Back::Red, &[]);
    arm.blind.kind = Some(BlindKind::Arm);
    arm.hands[HandType::HighCard].level = 2.0;
    arm.hands[HandType::HighCard].chips = 15.0;
    arm.hands[HandType::HighCard].mult = 2.0;
    score(arm, 16.0);
}

#[test]
fn gold_stake_round_economy_and_expiring_rental() {
    let mut g = hand(Back::Red, &[Joker::Joker]);
    g.run.dollars = 25.0;
    g.blind.chips = 1.0;
    g.areas.hand.cards[1].enhancement = Enhancement::Gold;
    g.areas.jokers[0].ability.rental = true;
    g.areas.jokers[0].ability.sticker = Some(Sticker::Perishable { tally: 1.0 });
    g.step(Action::Play(CardMask::first(1))).expect("clear small blind");
    // Tally 1 is active during this hand: +4 mult, 16*5 score.
    assert_eq!(g.run.last_hand_score, 80.0);
    // Rent costs $3, Gold held card pays $3 before interest, cancel exactly.
    assert_eq!(g.run.dollars, 25.0);
    let expired = &g.areas.jokers[0];
    assert_eq!(expired.ability.sticker, Some(Sticker::Perishable { tally: 0.0 }));
    assert!(expired.core.debuff);
    // Gold stake small blind reward is absent, 3 unused hands pay $3,
    // $25 cash earns the capped $5 interest.
    assert_eq!(g.round.cash_out, 8.0);
    g.step(Action::CashOut).expect("cash out");
    assert_eq!(g.run.dollars, 33.0);
}

#[test]
fn skipping_a_blind_does_not_spend_a_perishable_round() {
    let mut g = Game::new_run("RULES", Back::Red, Stake::Gold);
    g.inject(Inject::joker(Joker::Joker));
    g.areas.jokers[0].ability.sticker = Some(Sticker::Perishable { tally: 5.0 });
    g.step(Action::SkipBlind).expect("skip small blind");
    assert_eq!(g.areas.jokers[0].ability.sticker, Some(Sticker::Perishable { tally: 5.0 }));
    assert!(!g.areas.jokers[0].core.debuff);
}


#[test]
fn nonhand_slot_metadata_tracks_vouchers_and_negative_ownership() {
    use sim::data::{Edition, Planet, Voucher};
    use sim::inject::Consumable;
    fn expect(g: &Game, joker: f64, consumable: f64) {
        let limits = &g.areas.limits;
        assert_eq!((limits.jokers.limit, limits.jokers.real), (joker, joker));
        assert_eq!((limits.consumables.limit, limits.consumables.real), (consumable, consumable));
        let restored = Game::from_dump(&g.to_dump()).expect("roundtrip slot metadata");
        assert_eq!(restored.areas.limits, *limits);
    }
    let mut g = Game::new_run("SLOTS", Back::Red, Stake::Gold);
    expect(&g, 5.0, 2.0);
    g.inject(Inject::Voucher(Voucher::CrystalBall));
    expect(&g, 5.0, 3.0);
    g.inject(Inject::Voucher(Voucher::Antimatter));
    expect(&g, 6.0, 3.0);
    g.inject(Inject::Joker { joker: Joker::Joker, edition: Some(Edition::Negative), eternal: false });
    expect(&g, 7.0, 3.0);
    g.inject(Inject::Consumable { card: Consumable::Planet(Planet::Pluto), edition: Some(Edition::Negative) });
    expect(&g, 7.0, 4.0);
    g.step(Action::SelectBlind).expect("first blind");
    g.step(Action::SellJoker(0)).expect("remove negative joker");
    expect(&g, 6.0, 4.0);
    g.step(Action::SellConsumable(0)).expect("remove negative consumable");
    expect(&g, 6.0, 3.0);
}

#[test]
fn manual_discard_highlight_updates_only_blind_check_flag() {
    for (blind, expected) in [(BlindKind::Plant, false), (BlindKind::Psychic, true), (BlindKind::Eye, true), (BlindKind::Mouth, true), (BlindKind::Arm, true), (BlindKind::Ox, true)] {
        let mut g = hand(Back::Red, &[]);
        g.blind.kind = Some(blind);
        g.blind.triggered = !expected;
        g.blind.eye_hands.insert(HandType::HighCard);
        g.blind.only_hand = Some(HandType::Pair);
        g.round.most_played_hand = HandType::HighCard;
        g.hands[HandType::HighCard].level = 2.;
        let (cash, eye, mouth, level) = (g.run.dollars, g.blind.eye_hands, g.blind.only_hand, g.hands[HandType::HighCard].level);
        g.step(Action::Discard(CardMask::first(1))).expect("manual discard");
        assert_eq!(g.blind.triggered, expected, "{blind:?}");
        assert_eq!(g.run.dollars, cash, "discard check never pays Ox");
        assert_eq!(g.hands[HandType::HighCard].level, level, "discard check never levels down Arm");
        assert_eq!(g.blind.eye_hands, eye);
        assert_eq!(g.blind.only_hand, mouth);
    }
}

#[test]
fn spectral_created_card_metadata_and_downstream_parity() {
    use serde_json::Value;
    use sim::data::{Spectral, Tarot};
    use sim::inject::Consumable;
    fn normalise(v: &mut Value, ids: &[u32]) {
        match v {
            Value::Object(m) => {
                if m.get("sort_id").and_then(Value::as_f64).is_some_and(|id| ids.iter().any(|&i| id == f64::from(i))) && m.contains_key("added_to_deck") {
                    m.insert("added_to_deck".into(), Value::Bool(false));
                }
                for x in m.values_mut() { normalise(x, ids); }
            }
            Value::Array(a) => for x in a { normalise(x, ids); },
            _ => {}
        }
    }
    for (spectral, n) in [(Spectral::Familiar, 3), (Spectral::Grim, 2), (Spectral::Incantation, 4)] {
        let mut g = hand(Back::Red, &[Joker::Hologram]);
        g.blind.kind = Some(BlindKind::Plant);
        let before = g.areas.playing_card_count();
        let xmult = g.areas.jokers[0].ability.x_mult;
        g.inject(Inject::Consumable { card: Consumable::Spectral(spectral), edition: None });
        let prior_id = g.areas.last_id;
        g.step(Action::UseConsumable { index: 0, targets: CardMask::EMPTY }).expect("spectral creates cards");
        let created: Vec<_> = g.areas.hand.cards.iter().filter(|c| c.core.id > prior_id).collect();
        assert_eq!(created.len(), n, "{spectral:?}");
        assert!(created.iter().all(|c| !c.core.added_to_deck));
        assert_eq!(g.areas.playing_card_count(), before + n - 1);
        assert_eq!(g.areas.jokers[0].ability.x_mult, xmult + (n as u32 as f64) * 0.25);
        let ids: Vec<_> = created.iter().map(|c| c.core.id).collect();
        let slot = g.areas.hand.cards.iter().position(|c| c.core.id == ids[0]).expect("created card in hand");
        for consumable in [Some(Consumable::Spectral(Spectral::Aura)), Some(Consumable::Tarot(Tarot::HangedMan)), None] {
            let mut fixed = g.clone();
            let mut historical = g.clone();
            for c in &mut historical.areas.hand.cards { if ids.contains(&c.core.id) { c.core.added_to_deck = true; } }
            if let Some(card) = consumable {
                for b in [&mut fixed,&mut historical] {
                    b.inject(Inject::Consumable { card, edition: None });
                    let targets = [slot].into_iter().collect();
                    b.step(Action::UseConsumable { index: 0, targets }).expect("created card edition or destruction");
                }
            } else {
                for b in [&mut fixed,&mut historical] { b.step(Action::Play([slot].into_iter().collect())).expect("score under Plant"); }
            }
            let mut old = historical.to_dump(); normalise(&mut old, &ids);
            let mut new = fixed.to_dump(); normalise(&mut new, &ids);
            assert_eq!(new, old, "{spectral:?} downstream metadata-only difference");
        }
    }
}

#[test]
fn orbital_choices_use_ante_keys_not_visit_order() {
    use sim::game::{BlindSlot, OrbitalChoices, PerBlind};
    let mut game = Game::new_run("TEST", Back::Red, Stake::White);
    let mut lower = OrbitalChoices { ante: 0, hands: PerBlind::all(Some(HandType::Pair)) };
    lower.hands[BlindSlot::Big] = Some(HandType::Flush);
    let initial = game.tags.orbital_choices[0];
    game.tags.orbital_choices.push(lower);
    let reversed = game.to_dump();
    assert_eq!(reversed["orbital_choices"][0]["ante"].as_i64(), Some(0));
    assert_eq!(reversed["orbital_choices"][0]["Big"].as_str(), Some("Flush"));
    assert_eq!(reversed["orbital_choices"][1]["ante"].as_i64(), Some(i64::from(initial.ante)));
    game.tags.orbital_choices.swap(0, 1);
    assert_eq!(reversed, game.to_dump());
    assert_eq!(Game::from_dump(&reversed).unwrap().to_dump(), reversed);
    game.tags.orbital_choices[0].hands[BlindSlot::Big] = Some(HandType::Straight);
    assert_ne!(reversed, game.to_dump());
    let mut duplicate = reversed.clone();
    let entry = duplicate["orbital_choices"][0].clone();
    duplicate["orbital_choices"].as_array_mut().unwrap().push(entry);
    assert!(Game::from_dump(&duplicate).is_err());
}
