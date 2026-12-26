//! Research snapshot continuation must neither leak nor freeze unseen vouchers.

use std::sync::Arc;
use sim::balatro::{
	ACT_PLAY, ACT_SELECT_BLIND, BalConfig, BalEnv, HS_CTX, N_ACTIONS, N_SEL_VERBS,
	OBS_SIZE, SEL_F, SPEC_WIDTH, load_starts,
};
use sim::data::Back;
use sim::game::Phase;
use sim::{Stake, num, obs};

fn actor_obs(env: &mut BalEnv) -> (Vec<f32>, [f32; SEL_F], [u8; N_ACTIONS], [i32; N_SEL_VERBS * SPEC_WIDTH], [i32; HS_CTX]) {
	let (mut o, mut s, mut m, mut p, mut h) = (
		vec![0.0; OBS_SIZE], [0.0; SEL_F], [0; N_ACTIONS], [0; N_SEL_VERBS * SPEC_WIDTH], [0; HS_CTX],
	);
	env.write_all_obs(&mut o, &mut s, &mut m, &mut p, &mut h);
	(o, s, m, p, h)
}

#[test]
fn voucher_redeal_snapshot_and_script() {
	let mut env = BalEnv::try_new(BalConfig {
		back: Back::Checkered,
		stake: Stake::White,
		record: true,
		hide_face_down: true,
		..BalConfig::default()
	}).unwrap();
	env.reset("VOUCHER1").expect("feasible test world");
	let original = actor_obs(&mut env);
	assert_eq!(original.0[43], 0.0);
	let root = Arc::new(load_starts(env.script(), &[0]).unwrap().remove(0));
	let mut vouchers = Vec::new();
	for i in 0..8 {
		env.set_start(Some(root.clone()), true);
		env.reset(&format!("VOCH{i}")).expect("feasible test world");
		assert!(actor_obs(&mut env) == original, "public actor input changed across hidden redeal");
		vouchers.push(env.game().shop.voucher);
		let steps = env.script().lines().count() - 1;
		let replay = load_starts(env.script(), &[steps]).unwrap().remove(0);
		assert_eq!(replay.game.shop.voucher, env.game().shop.voucher);
	}
	assert!(vouchers.iter().any(|v| *v != vouchers[0]));
	// Play a natural first blind to see its voucher, then restart from the
	// recorded shop. Visible voucher and whole actor observation stay fixed.
	env.set_start(None, false);
	env.reset("VOUCHER1").expect("feasible test world");
	assert!(!env.step_select(num::id(ACT_SELECT_BLIND), &[]).illegal);
	while env.game().flow.phase == Phase::Round {
		let mask = obs::top_plays(env.game(), 1)[0].mask;
		let picks: Vec<i32> = mask.indices().map(num::id).collect();
		assert!(!env.step_select(num::id(ACT_PLAY), &picks).illegal);
	}
	assert_eq!(env.game().flow.phase, Phase::Shop);
	let shown = env.game().shop.voucher;
	let original = actor_obs(&mut env);
	assert!(original.0[43] > 0.0);
	let steps = env.script().lines().count() - 1;
	let root = Arc::new(load_starts(env.script(), &[steps]).unwrap().remove(0));
	for i in 0..8 {
		env.set_start(Some(root.clone()), true);
		env.reset(&format!("VOCH{i}")).expect("feasible test world");
		assert_eq!(env.game().shop.voucher, shown);
		assert!(actor_obs(&mut env) == original, "public actor input changed across hidden redeal");
	}
}
