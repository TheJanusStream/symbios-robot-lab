//! The body plans Generation 0 and each generation's fresh robots are drawn
//! from: the skink, two relatives of it and an insect, written so that
//! evolution can build on them.
//!
//! # One rule for every limb
//!
//! A body is a limb that bears limbs. One rule, `H`, grows every segment of
//! every limb: the pair of side limbs the segment bears, the hinge it hangs
//! on, the segment itself, and the rest of the limb. The trunk is a limb
//! whose segments each bear a pair of legs. A leg is a limb whose own side
//! limbs are told to have no segments, and so never grow. A second rule,
//! `P`, gives the last segment of a leg its foot sensor.
//!
//! One rule, because a rule no body uses decays: mutation changes it freely
//! while it shows nowhere, and by the time a body needs it it is broken. An
//! earlier draft kept a rule of its own for a leg with a knee, and after 100
//! generations that rule was broken in nearly every champion. Here the rule
//! that grows a limb of several segments is the one every trunk uses, so a
//! leg can always become such a limb. And the insect is written with it too,
//! so any two plans cross into a whole body.
//!
//! # What one mutation can change
//!
//! Every measure is a constant, and there are two sets of them for the
//! legs: one for the first pair, one (`leg2`, `splay2`, ...) for all pairs
//! behind it. How long and thick a leg is, how far out it hangs, how far its
//! hip swings fore and aft, how it leans (fore or aft), splays (outward) and
//! how its hinge is twisted (at 1 it swings the leg fore and aft, a whole
//! more or less and it lifts it) are each one constant away.
//!
//! These measures are what most of the distance comes from. While all legs
//! were alike and hung straight down, champions walked 21.2 m on the flat
//! floor (this skink bred alone, 16 seeds of 100 generations); with lean,
//! splay and twist, still one set for all legs, 26.0 m; with a second set,
//! 37.3 m.
//!
//! The axiom works out how many segments each limb has, so one mutated
//! constant can also change the build:
//!
//! - **A knee.** A leg has `round(segs)` segments, one to three, each
//!   `leg / that` long. `segs` starts at 1.35 in the skink; past 1.5 both
//!   front legs are split into two halves of their old length with a hinge
//!   between them that turns `bend` either way, `segs2` splits the legs
//!   behind, and `kink` turns the shin against the thigh. A split leg is as
//!   long as it was, hip to foot. 6 percent of the mutations of a skink split
//!   a pair.
//! - **A pair of legs.** The trunk has `round(trunk / link)` segments, one
//!   to six, each bearing a pair: 7 percent of the mutations of a skink or
//!   a scout grow a third, 9 percent of an eel's, 3 percent of an insect's a
//!   fourth.
//!
//! Two things outside the plans let such a growth live. A fresh body is
//! derived with a step more than it needs (see `INITIAL_LSYSTEM_ITERATIONS`),
//! so what grew is whole at once. And a child takes each constant whole from
//! one parent or the other (see `AgentGenotype::crossover`): averaged, as
//! they once were, a count that had just passed a threshold fell back under
//! it in the first child.
//!
//! # Why an insect
//!
//! Evolution climbs the hill it starts on. Bred from six other bodies, 2 of
//! 48 champions came back to the skink's build: a new joint costs a child
//! most of its parent's score, since the brain does not know it yet. So the
//! plans start on two hills. Which one is higher depends on the ground: on
//! steps the insect, bred alone, walks 31 m where all four plans in one gene
//! pool walk 10 m (16 seeds of 100 generations). In one pool the insect is
//! gone by the second generation, because it needs longer to begin; with
//! `GeneticAlgorithm::Species` every plan has a line of its own and the time.
//!
//! # How a plan is written
//!
//! The rates below are those of the default mutation rate, 0.3.
//!
//! - **Every number evolution should tune is a constant the axiom names.**
//!   The L-system copies a constant's value into the rules when it reads
//!   them, so afterwards a mutated constant reaches the body only through
//!   the axiom, which hands each one down as a module parameter. That goes
//!   for the joints' ranges too: a draft that wrote them into the axiom as
//!   plain numbers, where nothing mutates, walked a quarter less far. A
//!   given constant changes in about one body mutation in seven, by up to a
//!   fifth.
//! - **A turn is a constant's distance from 1.** A constant changes by a
//!   share of itself, so one that stood at 0 would never leave it: `splay`
//!   at 1 is no splay, at 1.2 it is 12 degrees out, at 0.8 12 degrees in.
//! - **The axiom does the arithmetic and holds the bounds.** Mutation never
//!   edits the axiom, and it flips `*` to `/`, `+` to `-` and `>` to `<`
//!   wherever a rule has one, but leaves `min`, `max`, `round`, `sqrt`, a
//!   power and a unary minus alone. So counts are rounded and clamped there,
//!   lengths divided there, and the measures the physics cannot bear are
//!   bounded there: the trunk no thinner than 0.3 m (thinner, it tears), a
//!   hip turning no further than 0.75 rad either way (unbounded, 11 robots a
//!   generation were culled late in a run; bounded, 6), the trunk's joints
//!   1.2 rad, a knee 1 rad, a splay 70 degrees.
//! - **Nothing a body is made of is free.** A leg is set out from the trunk
//!   by a move that builds no part, so the way from trunk to hip weighs
//!   nothing and cannot be seen. Unbounded, that `reach` grew from 0.8 m to
//!   a median of 1.5 m on the flat floor and 1.7 m on rough ground in 100
//!   generations, and the legs hung about a metre of empty air from the
//!   body. The axiom holds a hip within 0.25 m of where its leg would touch
//!   the trunk's flank. The bound does not know the head, which the first
//!   pair of legs hangs from, and mutation can still set a move of its own
//!   into a rule and lengthen it.
//! - **The rules compute nothing, not even the count-down.** A limb counts
//!   its segments down by taking a square root, which mutation cannot flip.
//!   An earlier count-down subtracted (`n - 100`). With the sign flipped,
//!   which 1.5 percent of the mutations of a body did, every limb grew a
//!   whole segment with every step: legs of two, three and four parts, each
//!   as long as the leg had been, on a body of 26 parts.
//! - **A limb ends on a number, not below one.** The limb rule grows while
//!   its count is above the end mark `z`, a parameter the axiom hands down,
//!   and a finished limb's count is the mark itself. The L-system calls two
//!   numbers equal within a part in a hundred million, so neither `n > z`
//!   nor the `n < z` mutation makes of it holds for a finished limb, and
//!   nothing can wake one. The limbs that are told to have no segments
//!   count `z` from the start. An earlier draft ended a limb below a
//!   threshold (`n > 30`). Mutation also copies rules, and a copy whose
//!   comparison then flipped matched every finished limb and every limb
//!   that was to have no segments: 41 parts at four steps, more than the
//!   lab takes at five. With the mark, such a copy matches nothing and the
//!   body is the one it was.
//! - **A condition holds one comparison.** The L-system reads `a & b` and
//!   writes it back as `a && b`, which it cannot read again, and the lab
//!   stores bodies as written back. So "this limb is finished and is a leg"
//!   is `max(sqrt(n), c) <= 30`.
//! - **The foot has a rule of its own symbol.** On the limb's symbol a
//!   flipped comparison would let both rules match one module, and which
//!   applied would be a draw from the body's seed. On its own, the flip
//!   moves the sensors from the feet to the trunk and changes no part.
//! - **No plan uses a turn and its opposite.** Mutation swaps `+` with `-`,
//!   `&` with `^` and `\` with `/`, but only in a plan that contains both
//!   of a pair. A flipped `-(90)` would grow every leg upward, so the plans
//!   turn with `-`, `&` and `/` alone (`-(270)` where `+(90)` would read
//!   better, `/(-t)` to undo `/(t)`).
//! - **Numbers that must hold are large, or are no numbers.** Mutation
//!   nudges a number in a rule by about 0.09 whatever its size: nothing to
//!   90 degrees, a 4000 N m motor, the 30 between a last segment's 10 and
//!   the 100 a trunk's legs count at least. The limb rule's own condition
//!   compares two parameters and holds no number at all.
//! - **A rule takes 32 parameters at most** (the L-system's limit), and `H`
//!   has 31. So a leg is told from the trunk by its side limbs' count, not by
//!   a parameter of its own, and a knee turns as far one way as the other.
//! - **New rules get new names.** A child takes each rule from one parent
//!   or the other by the rule's symbol. The rules were `L` and `Y` while
//!   limbs counted in hundreds and `G` and `T` while all legs were alike; an
//!   axiom of one kind, crossed with a rule of another, would hand it
//!   parameters it cannot read. Under names of their own the old rules ride
//!   along unused in a child of a robot kept from before and one of these,
//!   and the child is a body of its first parent's kind.
//!
//! `examples/bodyplans.rs` measures all of this for any plan, without or
//! with physics, and `evolve --plans DIR` breeds from the plans of a folder
//! in place of these.
//!
//! # The rules
//!
//! `H(n, z, m, r, dl, dh, fl, fh, u, t, v, c, a, b, w, el, eh, p, s, o, c2,
//! a2, b2, w2, e2, h2, p2, s2, o2, g, q)` is what is left of a limb.
//!
//! - `n` counts its segments: 10 to the power of 2 to the power of their
//!   number, so 100 for one segment, 10 000 for two and 100 000 000 for
//!   three, and its square root is the count of a limb one segment shorter.
//!   `z` is the end mark, 10: the count of a limb with no segment left.
//! - The segments are each `m` long and `r` in radius, the next one on a
//!   hinge that turns `dl` one way and `dh` the other, those after it `fl`
//!   and `fh`. The next one is turned out by `u` and its hinge twisted by
//!   `t`, those after it are turned by `v` and not twisted.
//! - `c`, `a`, `b`, `w`, `el`, `eh`, `p`, `s` and `o` are the side limbs it
//!   bears next: how many segments they count, a segment's length and
//!   radius, how far out they are set, the ranges of their first hinge, and
//!   their lean, splay and twist. `c2` to `o2` are the same for all side
//!   limbs after those, and `g` and `q` the range and turn of every further
//!   hinge of a side limb: its knees.
//!
//! While `n` is above `z` the rule grows one segment and hands the square
//! root of `n` on to the limb's remainder, for which the second set of side
//! limbs is now the first. Before the segment, to either side and `w` out, it
//! sets the side limbs, mirrored, whose own side limbs count `z`, no
//! segments. After the segment, `P`.
//!
//! `P(n, c)` is a foot in waiting: where the segment before it was the
//! limb's last (the root of `n` is 10) and the limb is a leg (its side limbs
//! count `z`, 10, where a trunk's count 100 at least) it becomes a touch
//! sensor.
//!
//! The turns before a side limb are the legs': out sideways (a quarter turn
//! to the side, the reach, a quarter turn back), then down, so that the
//! hinges swing fore and aft.

/// The parameters of the limb rule.
macro_rules! limb {
    () => {
        "H(n, z, m, r, dl, dh, fl, fh, u, t, v, c, a, b, w, el, eh, p, s, o, \
         c2, a2, b2, w2, e2, h2, p2, s2, o2, g, q)"
    };
}

/// A side limb, a quarter turn `$out` to the side and `$back` again: a limb
/// of the measures its parent was handed for its side limbs, whose own side
/// limbs count the end mark, no segments. `$sign` is empty on one side and a
/// minus on the other, so that the two limbs mirror each other.
macro_rules! side_limb {
    ($out:literal, $back:literal, $sign:literal) => {
        concat!(
            "[ &(",
            $out,
            ") f(w) &(",
            $back,
            ") -(90) /(90) &(p) H(c, z, a, b, el, eh, g, g, ",
            $sign,
            "s, ",
            $sign,
            "o, ",
            $sign,
            "q, z, 0, 0, 0, 0, 0, 0, 0, 0, z, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) ]"
        )
    };
}

/// The rule every limb grows by, a segment a step: its pair of side limbs,
/// its hinge's turns and the hinge, the segment, the foot it may become, the
/// rest of the limb.
macro_rules! segment_rule {
    () => {
        concat!(
            limb!(),
            " : n > z -> ",
            side_limb!("90", "-90", ""),
            " ",
            side_limb!("-90", "90", "-"),
            " -(u) /(t) Jl(-dl, dh, 4000, 5) J K(m, r) /(-t) P(n, c)",
            " H(sqrt(n), z, m, r, fl, fh, fl, fh, v, 0, v,",
            " c2, a2, b2, w2, e2, h2, p2, s2, o2, c2, a2, b2, w2, e2, h2, p2, s2, o2, g, q)"
        )
    };
}

/// The foot: a touch sensor on the last segment of a leg.
macro_rules! foot_rule {
    () => {
        "P(n, c) : max(sqrt(n), c) <= 30 -> St"
    };
}

/// How many segments the trunk has: its length in links, rounded, one to
/// six.
macro_rules! trunk_segments {
    () => {
        "min(6, max(1, round(trunk / link)))"
    };
}

/// How many segments the legs of pair set `$set` have: their `segs` rounded,
/// one to three.
macro_rules! leg_segments {
    ($set:literal) => {
        concat!("min(3, max(1, round(segs", $set, ")))")
    };
}

/// A turn (degrees) of `$scale` for every whole that a constant lies off 1,
/// no further than `$most` either way. At 1 there is none: a constant changes
/// by a share of itself, so one that stood at 0 would never leave it.
macro_rules! turn {
    ($off_one:expr, $scale:literal, $most:literal) => {
        concat!(
            "min(", $most, ", max(-", $most, ", (", $off_one, ") * ", $scale, "))"
        )
    };
}

/// What the axiom hands the trunk for one set of its pairs of legs, the
/// first pair's (`$set` empty) or all later ones' (`"2"`): their segments, a
/// segment's length and radius, how far out they hang, the hips' ranges fore
/// and aft, and their lean, splay and twist.
///
/// A leg hangs `reach` out from the trunk's axis, but no further than a
/// quarter of a metre beyond where it would touch the trunk's flank. The way
/// out builds no part, and unbounded it grew to two metres and more.
macro_rules! legs {
    ($set:literal) => {
        concat!(
            "10 ^ (2 ^ ",
            leg_segments!($set),
            "), leg",
            $set,
            " / ",
            leg_segments!($set),
            ", shank",
            $set,
            ", min(reach",
            $set,
            ", max(girth, 0.3) + shank",
            $set,
            " + 0.25), min(fore",
            $set,
            ", 0.75), min(aft",
            $set,
            ", 0.75), ",
            turn!(concat!("lean", $set, " - 1"), "60", "45"),
            ", ",
            turn!(concat!("splay", $set, " - 1"), "60", "70"),
            ", ",
            turn!(concat!("twist", $set, " - 1"), "90", "90")
        )
    };
}

/// What the axiom hands the trunk after the head: back to the head's centre,
/// a quarter turn to lie level, then the trunk as a limb (its segments, the
/// end mark, a segment's length and radius, its joints' ranges, no turns)
/// and what its side limbs, the legs, are to be: the first pair, the later
/// ones, and the knees' range and kink. Counts, lengths and bounds are
/// worked out here, where mutation does not reach: a count of segments is
/// handed down as 10 to the power of 2 to the power of it, which the rule
/// counts down by square roots, and a leg's segments are each the leg's
/// length divided by their number.
macro_rules! trunk_start {
    () => {
        concat!(
            "f(0 - head) -(270) H(10 ^ (2 ^ ",
            trunk_segments!(),
            "), 10, link, max(girth, 0.3),",
            " min(yawl, 1.2), min(yawr, 1.2), min(yawl, 1.2), min(yawr, 1.2), 0, 0, 0, ",
            legs!(""),
            ", ",
            legs!("2"),
            ", min(bend, 1), ",
            turn!("1 - kink", "60", "80"),
            ")"
        )
    };
}

/// The two rules every plan shares.
macro_rules! rules {
    () => {
        concat!("\n", segment_rule!(), "\n", foot_rule!())
    };
}

/// A plan's constants: its trunk's measures, then its legs', which every
/// pair starts with alike: `leg` long and `shank` in radius, `segs`
/// segments, `reach` out from the trunk's axis, the hips turning `hip` (rad)
/// either way and the knees `bend`, and the turns `splay`, `twist` and `kink`
/// (1: none).
macro_rules! constants {
    (
        head $head:literal, trunk $trunk:literal, link $link:literal, girth $girth:literal,
        leg $leg:literal, segs $segs:literal, shank $shank:literal, reach $reach:literal,
        hip $hip:literal, bend $bend:literal,
        splay $splay:literal, twist $twist:literal, kink $kink:literal
    ) => {
        concat!(
            "#define head ",
            $head,
            "\n#define trunk ",
            $trunk,
            "\n#define link ",
            $link,
            "\n#define girth ",
            $girth,
            "\n#define yawl 0.5\n#define yawr 0.5\n#define bend ",
            $bend,
            "\n#define kink ",
            $kink,
            "\n#define leg ",
            $leg,
            "\n#define segs ",
            $segs,
            "\n#define shank ",
            $shank,
            "\n#define reach ",
            $reach,
            "\n#define fore ",
            $hip,
            "\n#define aft ",
            $hip,
            "\n#define lean 1.0\n#define splay ",
            $splay,
            "\n#define twist ",
            $twist,
            "\n#define leg2 ",
            $leg,
            "\n#define segs2 ",
            $segs,
            "\n#define shank2 ",
            $shank,
            "\n#define reach2 ",
            $reach,
            "\n#define fore2 ",
            $hip,
            "\n#define aft2 ",
            $hip,
            "\n#define lean2 1.0\n#define splay2 ",
            $splay,
            "\n#define twist2 ",
            $twist,
            "\n"
        )
    };
}

/// The skink's measures, the scout's too: a trunk of 2.3 links, so that a
/// tenth more of it brings a third segment, and legs of 1.35 segments, so
/// that a ninth more splits them.
macro_rules! skink_constants {
    () => {
        constants!(
            head "0.52", trunk "2.75", link "1.2", girth "0.36",
            leg "0.8", segs "1.35", shank "0.2", reach "0.8",
            hip "0.7", bend "0.1",
            splay "1.0", twist "1.0", kink "1.0"
        )
    };
}

/// The names of the plans in [`MORPHOLOGY_POOL`], in its order.
pub const PLAN_NAMES: &[&str] = &["Skink", "Scout", "Eel", "Insect"];

/// The place in [`MORPHOLOGY_POOL`] of the plan called `name`, in any case.
pub fn plan_named(name: &str) -> Option<usize> {
    PLAN_NAMES
        .iter()
        .position(|plan| plan.eq_ignore_ascii_case(name))
}

/// The body plans, as L-system sources, for the lab's starting seven
/// derivation steps (the insect needs six, the others four; the rest are in
/// hand).
pub const MORPHOLOGY_POOL: &[&str] = &[
    // -- Skink ---------------------------------------------------------
    // A head, two pairs of stiff legs and a tail: a trunk of two segments,
    // six motors.
    concat!(
        skink_constants!(),
        "omega: O(head) Si ",
        trunk_start!(),
        rules!()
    ),
    // -- Scout ---------------------------------------------------------
    // The skink with an ultrasonic eye on a welded stalk, reaching out past
    // the head and looking at the ground ahead (-(135) from the growth axis,
    // which points down once the robot is turned over, then a quarter turn):
    // it reads how high and how pitched the head rides. The same measures as
    // the skink, so evolution decides only whether the eye is worth having.
    concat!(
        skink_constants!(),
        "omega: O(head) Si [ Jf -(135) C(head * 2) -(270) Su ] ",
        trunk_start!(),
        rules!()
    ),
    // -- Eel -----------------------------------------------------------
    // A trunk of short links on short legs with a tail tip that slides in
    // and out instead of turning: seven motors, one of them the lab's
    // slider. The tip is set in the axiom, after the trunk (`Ja(0, 1, 0)`
    // turns the joint's axis to the growth direction before `Jp` makes it
    // prismatic), so like the scout's eye it cannot be lost.
    concat!(
        constants!(
            head "0.5", trunk "1.9", link "0.8", girth "0.36",
            leg "0.7", segs "1.35", shank "0.2", reach "0.7",
            hip "0.7", bend "0.1",
            splay "1.0", twist "1.0", kink "1.0"
        ),
        "omega: O(head) Si ",
        trunk_start!(),
        " Ja(0, 1, 0) Jl(-0.2, 0.2, 1500, 5) Jp K(link, max(girth, 0.3))",
        rules!()
    ),
    // -- Insect --------------------------------------------------------
    // Three pairs of legs with knees: a thigh out and up from the hip (60
    // degrees off the way down), its hinge turned a quarter so that the hip
    // lifts the leg, and a shin straight down whose knee swings it fore and
    // aft. Fifteen motors. Another hill for evolution to start on: from the
    // stiff-legged plans it has not come here in a hundred generations.
    concat!(
        constants!(
            head "0.52", trunk "3.6", link "1.2", girth "0.36",
            leg "1.2", segs "2.0", shank "0.15", reach "0.45",
            hip "0.5", bend "0.7",
            splay "2.0", twist "2.0", kink "2.0"
        ),
        "omega: O(head) Si ",
        trunk_start!(),
        rules!()
    ),
];
