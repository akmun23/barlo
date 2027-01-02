//! Fixed-size numeric observation and factored action space for learning
//! agents.
//!
//! **Observation**: a set of entity tokens (hand, jokers, consumables, shop,
//! pack, tags, blinds, poker-hand levels, remaining deck and discard pile)
//! plus a global feature vector. Only information visible to a player is
//! encoded: the deck is a sorted multiset (draw order is hidden), face-down
//! cards hide their identity, and no RNG state is exposed.
//!
//! **Actions** are factored into an *op* (what to do, optionally on a
//! target token), an optional set of hand cards (chosen by a pointer in
//! increasing index order, so each set has exactly one encoding) and an
//! optional destination slot (for reordering).

mod public_context;
mod build_preview;
mod candidates;
pub mod center;
mod encode;
mod layout;
mod op;
mod order;
mod tokens;
mod zone;

pub use public_context::{
	PUBLIC_COPY_CONTEXT_V1_COLUMNS, PUBLIC_DISCARD_CONTEXT_V1_COLUMNS, PUBLIC_HISTORY_CONTEXT_V1_COLUMNS, TAG_CONTEXT_COLUMNS,
	public_copy_context_v1, public_discard_context_v1, public_history_context_v1, public_tag_context,
};
pub use build_preview::{
	BuildPreview, Capacity, ItemPreview, PREVIEW_CACHE, PREVIEW_HANDS, PREVIEW_ITEM_HANDS,
	PREVIEW_LOG_MAX, PREVIEW_RATIO_MAX, best_play, build_preview, capacity, virtual_round,
	virtual_worlds,
};
pub use candidates::{
	Candidate, PREVIEW_BUDGET, PREVIEW_PLAYS, PREVIEW_REFINE, PREVIEW_SAMPLES, PlayPreview,
	Scenarios, hidden_scoring_state, preview_score, reveals_stone_pips, top_plays, top_plays_limited,
	OrderedPlayPreview, ordered_play_preview,
};
pub use encode::{
	CAPACITY_FLOATS, GLOB_HAS_PREVIEW, GLOB_PREVIEW, encode, encode_opts, encode_with,
};
pub use layout::{
	GLOB_FLOAT, GLOB_FLOAT_V2, GLOB_INT, GLOB_VOCAB, Layout, MAX_CANDIDATES, MAX_HAND, MAX_OPS,
	MAX_TOKENS, OP_FLOAT, OP_INT, OP_ORDER_GAIN, ObsBuf, ObsMut, PREVIEW_TOK, TOK_FLOAT, TOK_INT,
	TOK_PREVIEW, TOK_VOCAB, TokInts,
};
pub use op::{CardArg, MAX_REARRANGES, Op, OpKind, OpOptions, decode, fallback, ops};
pub use order::{ORDER_GAIN_SCALE, ORDER_JOKERS, ORDER_PROPOSALS, ORDER_PROPOSAL_FEATURES, OrderComparison, OrderProposal, OrderSearchReport, OrderSearchScope, order_gain, order_label, order_proposals, order_search, selected_order_search};
pub use tokens::{hand_id, unseen_pool};
pub use zone::{ItemZone, Zone};
