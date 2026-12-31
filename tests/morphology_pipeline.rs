//! Integration tests for the L-System morphology → RobotBlueprint pipeline.
//!
//! These tests verify that L-System source strings produce valid robot
//! topologies with the expected number of modules, joints, and joint types.

use rand::SeedableRng;
use rand_pcg::Pcg64;
use symbios::System;
use symbios::vm::Op;
use symbios_robot::{JointType, RobotConfig, RobotInterpreter, SensorType};
use symbios_robot_lab::core::config::BrainEncoding;
use symbios_robot_lab::core::descriptor::BodyTraits;
use symbios_robot_lab::core::genome::{AgentGenotype, INITIAL_LSYSTEM_ITERATIONS};
use symbios_robot_lab::core::presets::{MORPHOLOGY_POOL, PLAN_NAMES};
use symbios_robot_lab::simulation::body::legs;
use symbios_robot_lab::simulation::generation::MIN_MOTORS;
use symbios_robot_lab::simulation::hyperneat::fresh_cppn;
use symbios_robot_lab::simulation::lifecycle::{DerivedBody, derive_blueprint};
use symbios_robot_lab::simulation::spawn::spawn_rotation;

/// The bodies the unit tests use too (`core::fixtures` is compiled for tests
/// only, so this crate includes the file itself).
#[path = "../src/core/fixtures.rs"]
mod fixtures;

/// Parse an L-System morphology string and build a RobotBlueprint.
fn build_blueprint_from_source(source: &str) -> symbios_robot::RobotBlueprint {
    let mut sys = System::from_source(source).expect("valid L-System source");
    sys.derive(3).expect("derivation");

    let mut interpreter = RobotInterpreter::new(RobotConfig::default());
    interpreter.populate_standard_symbols(&sys.interner);
    interpreter.build_blueprint(&sys.state)
}

/// Count hinge joints in a blueprint (used for NEAT output sizing).
fn count_hinge_joints(bp: &symbios_robot::RobotBlueprint) -> usize {
    bp.joints
        .iter()
        .filter(|j| matches!(j.joint_type, JointType::Hinge { .. }))
        .count()
}

// ---------------------------------------------------------------------------
// Simple morphology tests
// ---------------------------------------------------------------------------

#[test]
fn simple_snake_produces_correct_topology() {
    let bp = build_blueprint_from_source("omega: B(1) J B(1) J B(1)");
    assert_eq!(bp.modules.len(), 3);
    assert_eq!(bp.joints.len(), 2);
    assert_eq!(count_hinge_joints(&bp), 2);
}

#[test]
fn single_module_no_joints() {
    let bp = build_blueprint_from_source("omega: B(1)");
    assert_eq!(bp.modules.len(), 1);
    assert_eq!(bp.joints.len(), 0);
}

#[test]
fn branching_creates_independent_limbs() {
    // Two branches from a central body
    let bp = build_blueprint_from_source("omega: B(1) [ J B(1) ] [ +(90) J B(1) ]");
    assert_eq!(bp.modules.len(), 3, "1 body + 2 branch segments");
    assert_eq!(bp.joints.len(), 2, "One joint per branch");
}

// ---------------------------------------------------------------------------
// Rule-based morphology tests
// ---------------------------------------------------------------------------

#[test]
fn rule_based_leg_expands_correctly() {
    let source = "\
#define len 0.5
omega: B(1) [ L ]
L -> J B(len) J B(len)";
    let bp = build_blueprint_from_source(source);
    assert_eq!(bp.modules.len(), 3, "1 body + 2 leg segments from L rule");
    assert_eq!(bp.joints.len(), 2, "2 joints from L rule expansion");
}

// ---------------------------------------------------------------------------
// Joints and sensors the body plans do not all use
// ---------------------------------------------------------------------------

#[test]
fn prismatic_joint_symbol_produces_prismatic_joint() {
    // Jp sets the next J's type to Prismatic; the resulting blueprint joint
    // should match JointType::Prismatic { .. }.
    let bp = build_blueprint_from_source("omega: B(1) Ja(0,1,0) Jl(-0.5,0.5,1000,2) Jp K(0.5)");
    assert_eq!(bp.modules.len(), 2);
    assert_eq!(bp.joints.len(), 1);
    assert!(
        matches!(bp.joints[0].joint_type, JointType::Prismatic { .. }),
        "Expected Prismatic joint, got {:?}",
        bp.joints[0].joint_type
    );
}

#[test]
fn end_effector_symbol_pins_ee_to_module() {
    // E(id) marks the end-effector at the turtle's current pose, pinned to
    // the module the turtle is standing on. One module + one EE.
    let bp = build_blueprint_from_source("omega: B(1) E(7)");
    assert_eq!(bp.modules.len(), 1);
    assert_eq!(bp.end_effectors.len(), 1);
    assert_eq!(bp.end_effectors[0].id, 7);
}

#[test]
fn ultrasonic_sensor_mounts_on_current_module() {
    // Su mounts an Ultrasonic sensor on the turtle's current module.
    let bp = build_blueprint_from_source("omega: B(1) Su");
    assert_eq!(bp.modules.len(), 1);
    assert_eq!(count_sensors(&bp, SensorType::Ultrasonic), 1);
}

/// Which way each sensor of `kind` on the body looks once the robot is
/// turned over to spawn.
fn gazes(bp: &symbios_robot::RobotBlueprint, kind: SensorType) -> Vec<bevy::math::Vec3> {
    let spawned = bevy::math::Quat::from_rotation_x(-std::f32::consts::PI);
    bp.modules
        .values()
        .flat_map(|m| m.sensors.iter().map(move |s| (m, s)))
        .filter(|(_, s)| s.sensor_type == kind)
        .map(|(m, s)| spawned * m.transform.1 * s.local_rotation * bevy::math::Vec3::Y)
        .collect()
}

/// The range each sliding joint moves within: the last limit about its own
/// axis.
fn slider_ranges(bp: &symbios_robot::RobotBlueprint) -> Vec<(f32, f32)> {
    bp.joints
        .iter()
        .filter_map(|joint| match joint.joint_type {
            JointType::Prismatic { axis } => joint
                .limits
                .iter()
                .rev()
                .find(|l| l.axis.normalize().dot(axis.normalize()).abs() > 0.999)
                .map(|l| (l.min, l.max)),
            _ => None,
        })
        .collect()
}

fn count_sensors(bp: &symbios_robot::RobotBlueprint, kind: SensorType) -> usize {
    bp.modules
        .values()
        .flat_map(|m| m.sensors.iter())
        .filter(|s| s.sensor_type == kind)
        .count()
}

/// Legs that end in a touch sensor and are moved by more than one joint.
fn kneed_legs(bp: &symbios_robot::RobotBlueprint) -> usize {
    let leg_of = legs(bp);
    let mut joints_on_leg = std::collections::HashMap::new();
    for joint in &bp.joints {
        if let Some(&leg) = leg_of.get(&joint.child_id) {
            *joints_on_leg.entry(leg).or_insert(0usize) += 1;
        }
    }
    bp.modules
        .iter()
        .filter(|(_, m)| m.sensors.iter().any(|s| s.sensor_type == SensorType::Touch))
        .filter_map(|(id, _)| leg_of.get(id))
        .filter(|leg| joints_on_leg.get(leg).copied().unwrap_or(0) > 1)
        .count()
}

/// Every fixture still builds a body with driven joints: they are what the
/// tests exercise sliders, ball joints, knees and stochastic rules with.
#[test]
fn every_fixture_grows_a_driven_body() {
    for (i, source) in fixtures::ALL.iter().enumerate() {
        assert!(
            count_hinge_joints(&build_blueprint_from_source(source)) > 0,
            "fixture {i}"
        );
    }
}

#[test]
fn bodies_slide_stand_on_limited_ankles_and_see() {
    // Tripod: each of the three shins slides along its leg, within the
    // limit given for it (the last limit about the leg's axis).
    let tripod = build_blueprint_from_source(fixtures::TRIPOD);
    assert_eq!(slider_ranges(&tripod), vec![(-0.15, 0.15); 3]);

    // Strider: four ball-jointed ankles, each with exactly its own two
    // limits (the leg's hinge limits cleared).
    let strider = build_blueprint_from_source(fixtures::STRIDER);
    let ankles: Vec<_> = strider
        .joints
        .iter()
        .filter(|j| j.joint_type == JointType::Ball)
        .collect();
    assert_eq!(ankles.len(), 4);
    for ankle in ankles {
        let ranges: Vec<(f32, f32)> = ankle.limits.iter().map(|l| (l.min, l.max)).collect();
        assert_eq!(ranges, vec![(-0.3, 0.3), (-0.45, 0.45)]);
    }

    // The former scout: one ultrasonic eye, looking forward (+X, the
    // direction the walker fitness rewards) and down once the robot is
    // turned over to spawn.
    let eyes = gazes(
        &build_blueprint_from_source(fixtures::SCOUT),
        SensorType::Ultrasonic,
    );
    assert_eq!(eyes.len(), 1);
    assert!(
        eyes[0].x > 0.5 && eyes[0].y < -0.5,
        "the eye looks along {}",
        eyes[0]
    );

    // The crawler's four legs have knees, the hexapod's six too: what
    // `kneed_legs` must see for the plans' test below to mean anything.
    assert_eq!(
        kneed_legs(&build_blueprint_from_source(fixtures::CRAWLER)),
        4
    );
    assert_eq!(
        kneed_legs(&build_blueprint_from_source(fixtures::HEXAPOD)),
        6
    );
}

// ---------------------------------------------------------------------------
// The body plans: what makes a plan one evolution can build on
// (see `core::presets`)
// ---------------------------------------------------------------------------

/// A plan's name and source.
fn plans() -> impl Iterator<Item = (&'static str, &'static str)> {
    PLAN_NAMES
        .iter()
        .copied()
        .zip(MORPHOLOGY_POOL.iter().copied())
}

/// The plans with four stiff legs that hang straight down: all but the
/// insect.
fn stiff_plans() -> impl Iterator<Item = (&'static str, &'static str)> {
    plans().filter(|(name, _)| *name != "Insect")
}

/// How many legs a plan has, and how many of them have knees.
fn legs_and_knees(name: &str) -> (usize, usize) {
    if name == "Insect" { (6, 6) } else { (4, 0) }
}

/// A plan's body after `steps` derivation steps.
fn body(source: &str, steps: usize) -> DerivedBody {
    derive_blueprint(source, 1, steps).expect("the plan derives")
}

/// `source` with constant `name` of both sets of legs, the first pair's and
/// the later ones', multiplied by `factor`.
fn with_both(source: &str, name: &str, factor: f64) -> String {
    let first = with_constant(source, name, factor);
    with_constant(&first, &format!("{name}2"), factor)
}

/// `source` with constant `name` multiplied by `factor`, as a constant
/// mutation would leave it.
fn with_constant(source: &str, name: &str, factor: f64) -> String {
    let mut system = System::from_source(source).expect("the plan parses");
    let value = system
        .constants
        .get_mut(name)
        .unwrap_or_else(|| panic!("no constant {name}"));
    *value *= factor;
    system.to_source()
}

/// A plan's genotype as breeding handles it.
fn genotype(source: &str, rng: &mut Pcg64) -> AgentGenotype {
    AgentGenotype::new(
        source.to_string(),
        1,
        BrainEncoding::HyperNeat,
        fresh_cppn(rng),
    )
}

/// The body a genotype grows, if the lab can score it.
fn scorable(genotype: &AgentGenotype) -> Option<DerivedBody> {
    derive_blueprint(
        &genotype.morphology,
        genotype.lsystem_seed,
        genotype.lsystem_iterations,
    )
    .filter(|body| body.num_outputs > MIN_MOTORS)
}

fn feet(derived: &DerivedBody) -> usize {
    count_sensors(&derived.blueprint, SensorType::Touch)
}

/// What a body is built of: its parts, hinges, sliders and feet. Two bodies
/// of one build differ only in their measures.
fn build_of(derived: &DerivedBody) -> [usize; 4] {
    let bp = &derived.blueprint;
    let sliders = bp
        .joints
        .iter()
        .filter(|j| matches!(j.joint_type, JointType::Prismatic { .. }))
        .count();
    [
        bp.modules.len(),
        count_hinge_joints(bp),
        sliders,
        feet(derived),
    ]
}

#[test]
fn every_plan_has_a_name() {
    assert_eq!(PLAN_NAMES.len(), MORPHOLOGY_POOL.len());
}

/// In the steps a fresh body gets, every plan grows a body with motors
/// enough to be scored, an IMU on its first part (the one that carries the
/// brain) and a touch sensor on every leg, four stiff ones or the insect's
/// six with knees: the foot terms of the fitness score steps only where there
/// are touch sensors.
#[test]
fn every_plan_grows_a_body_the_lab_scores() {
    for (name, source) in plans() {
        let derived = body(source, INITIAL_LSYSTEM_ITERATIONS);
        let bp = &derived.blueprint;
        assert!(
            derived.num_outputs > MIN_MOTORS,
            "{name}: {} motors",
            derived.num_outputs
        );
        let root = bp
            .root_module
            .and_then(|id| bp.modules.get(&id))
            .expect("a root");
        assert!(
            root.sensors
                .iter()
                .any(|s| s.sensor_type == SensorType::IMU),
            "{name}: no IMU on its first part"
        );
        let (legs, knees) = legs_and_knees(name);
        assert_eq!(feet(&derived), legs, "{name}");
        assert_eq!(kneed_legs(bp), knees, "{name}");
    }
}

/// The body traits quality diversity can spread robots over: every plan
/// spans 1.5 to 6 m. Its size, the edge of a cube as roomy as the box around
/// it, is shorter than its length (a plan is longer than it is wide or
/// tall) and about 2 m.
#[test]
fn every_plan_has_a_length_on_the_scale() {
    for (name, source) in plans() {
        let traits = BodyTraits::of(&body(source, INITIAL_LSYSTEM_ITERATIONS).blueprint);
        assert_eq!(traits.feet, legs_and_knees(name).0, "{name}: {traits:?}");
        assert!((1.5..6.0).contains(&traits.length), "{name}: {traits:?}");
        assert!((1.5..2.6).contains(&traits.size), "{name}: {traits:?}");
        assert!(traits.size < traits.length, "{name}: {traits:?}");
    }
}

/// Mutating a constant reaches the body only through the axiom (the rules
/// hold its value as it was when they were read), so the axiom names every
/// one of a plan's constants.
#[test]
fn a_plans_axiom_names_every_constant() {
    for (name, source) in plans() {
        let system = System::from_source(source).expect("the plan parses");
        let axiom = system.axiom_source.as_deref().expect("an axiom");
        let words: Vec<&str> = axiom
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .collect();
        for constant in system.constants.keys() {
            assert!(
                words.contains(&constant.as_str()),
                "{name}: the axiom does not use {constant}"
            );
        }
    }
}

/// Mutation flips `*` to `/` and `+` to `-` wherever a rule has one, so the
/// plans work their ratios out in the axiom and count a limb's segments
/// down by square roots, which mutation leaves alone: no rule adds,
/// subtracts, multiplies or divides. (A count-down that subtracted grew
/// every limb a whole segment per step once its sign had flipped.)
#[test]
fn a_plans_rules_compute_nothing() {
    for (name, source) in plans() {
        let system = System::from_source(source).expect("the plan parses");
        for rule in system.rules.values().flatten() {
            let params = rule
                .successors
                .iter()
                .flat_map(|m| m.params.iter().flatten());
            let mut ops = rule.condition.iter().flatten().chain(params);
            assert!(
                !ops.any(|op| matches!(op, Op::Add | Op::Sub | Op::Mul | Op::Div | Op::Pow)),
                "{name}: a rule computes"
            );
        }
    }
}

/// Mutation swaps a turn for its opposite (`+` and `-`, `&` and `^`, `\`
/// and `/`, `F` and `f`) only when the plan uses both, so no plan does: a
/// flipped `-(90)` would grow every leg upward.
#[test]
fn no_plan_uses_a_turn_and_its_opposite() {
    for (name, source) in plans() {
        let system = System::from_source(source).expect("the plan parses");
        for (a, b) in [("+", "-"), ("&", "^"), ("\\", "/"), ("F", "f")] {
            let both =
                system.interner.resolve_id(a).is_some() && system.interner.resolve_id(b).is_some();
            assert!(!both, "{name} uses both {a} and {b}");
        }
    }
}

/// Both legs of a pair come from one rule, so every part off the body's
/// midline starts with its mirror image on the other side.
#[test]
fn every_plan_is_the_same_on_both_sides() {
    for (name, source) in plans() {
        let derived = body(source, INITIAL_LSYSTEM_ITERATIONS);
        let parts: Vec<(bevy::math::Vec3, f32)> = derived
            .blueprint
            .modules
            .values()
            .map(|m| (m.transform.0, m.mass))
            .collect();
        for &(at, mass) in parts.iter().filter(|(at, _)| at.z.abs() > 1e-3) {
            let mirrored = bevy::math::Vec3::new(at.x, at.y, -at.z);
            assert!(
                parts
                    .iter()
                    .any(|&(other, m)| other.distance(mirrored) < 1e-3 && (m - mass).abs() < 1e-3),
                "{name}: the part at {at} has no mirror image"
            );
        }
    }
}

/// Growth is a threshold on a constant: a tenth more trunk (half of one
/// constant mutation's reach) gives the skink a third trunk segment, and
/// with the step a fresh body has in hand its pair of legs and their feet
/// at once.
#[test]
fn a_longer_trunk_grows_a_third_pair_of_legs_at_once() {
    let skink = MORPHOLOGY_POOL[0];
    let before = body(skink, INITIAL_LSYSTEM_ITERATIONS);

    let longer = with_constant(skink, "trunk", 1.1);
    let grown = body(&longer, INITIAL_LSYSTEM_ITERATIONS);
    assert_eq!(
        grown.num_outputs,
        before.num_outputs + 3,
        "a trunk hinge and two hips"
    );
    assert_eq!(feet(&grown), feet(&before) + 2);
    assert_eq!(kneed_legs(&grown.blueprint), 0);

    // A tenth less changes nothing: the plan does not sit on a threshold.
    let shorter = body(
        &with_constant(skink, "trunk", 0.9),
        INITIAL_LSYSTEM_ITERATIONS,
    );
    assert_eq!(build_of(&shorter), build_of(&before));
}

/// The lengths of the leg capsules of a body, a leg at a time: the parts
/// from each foot up to the trunk.
fn leg_lengths(derived: &DerivedBody) -> Vec<Vec<f32>> {
    chain_lengths(derived, true)
}

/// The lengths of the capsules of a body's chains (see `legs`), a chain at
/// a time: of those that carry a touch sensor, or of all of them, tails
/// too.
fn chain_lengths(derived: &DerivedBody, footed_only: bool) -> Vec<Vec<f32>> {
    let bp = &derived.blueprint;
    let leg_of = legs(bp);
    let mut by_leg: std::collections::BTreeMap<usize, Vec<f32>> = Default::default();
    let mut ids: Vec<_> = bp.modules.keys().copied().collect();
    ids.sort_unstable();
    for id in ids {
        let (Some(&leg), Some(module)) = (leg_of.get(&id), bp.modules.get(&id)) else {
            continue;
        };
        if let symbios_robot::ShapePrimitive::Capsule { height, .. } = module.shape {
            by_leg.entry(leg).or_default().push(height);
        }
    }
    let footed: std::collections::BTreeSet<usize> = bp
        .modules
        .iter()
        .filter(|(_, m)| m.sensors.iter().any(|s| s.sensor_type == SensorType::Touch))
        .filter_map(|(id, _)| leg_of.get(id).copied())
        .collect();
    by_leg
        .into_iter()
        .filter(|(leg, _)| !footed_only || footed.contains(leg))
        .map(|(_, lengths)| lengths)
        .collect()
}

/// The ranges (lowest, highest) of the hinges on the legs that end in a
/// foot, hips first then knees, a leg at a time.
fn leg_hinge_ranges(derived: &DerivedBody) -> Vec<Vec<(f32, f32)>> {
    let bp = &derived.blueprint;
    let leg_of = legs(bp);
    let footed: std::collections::BTreeSet<usize> = bp
        .modules
        .iter()
        .filter(|(_, m)| m.sensors.iter().any(|s| s.sensor_type == SensorType::Touch))
        .filter_map(|(id, _)| leg_of.get(id).copied())
        .collect();
    let mut by_leg: std::collections::BTreeMap<usize, Vec<(f32, f32)>> = Default::default();
    for joint in &bp.joints {
        let Some(&leg) = leg_of.get(&joint.child_id) else {
            continue;
        };
        if footed.contains(&leg)
            && let Some(limit) = joint.limits.last()
        {
            by_leg.entry(leg).or_default().push((limit.min, limit.max));
        }
    }
    by_leg.into_values().collect()
}

/// Whether every number of `got` is within a hundred-thousandth of `want`'s.
fn close(got: &[f32], want: &[f32]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-5)
}

/// The ranges of the hinges on the trunk (the parts on the body's midline),
/// lowest and highest.
fn trunk_hinge_ranges(derived: &DerivedBody) -> Vec<(f32, f32)> {
    let bp = &derived.blueprint;
    bp.joints
        .iter()
        .filter(|joint| matches!(joint.joint_type, JointType::Hinge { .. }))
        .filter(|joint| {
            bp.modules
                .get(&joint.child_id)
                .is_some_and(|m| m.transform.0.z.abs() < 1e-3)
        })
        .filter_map(|joint| joint.limits.last().map(|limit| (limit.min, limit.max)))
        .collect()
}

/// One mutated constant splits a pair of legs: a tenth and a half more
/// `segs` (within one constant mutation's reach) and both of the skink's
/// front legs are two halves of their old length with a hinge between them,
/// turning by `bend` either way; `segs2` does it to the pairs behind. A leg is
/// as long as it was, so the body stands as high. Nothing else changes, and
/// the body is whole at once.
#[test]
fn one_constant_splits_a_pair_of_legs_in_two() {
    let skink = MORPHOLOGY_POOL[0];
    let before = body(skink, INITIAL_LSYSTEM_ITERATIONS);
    let stiff = leg_lengths(&before);
    assert_eq!(stiff.len(), 4);
    assert!(stiff.iter().all(|leg| close(leg, &[0.8])), "{stiff:?}");

    for set in ["segs", "segs2"] {
        let pair = body(&with_constant(skink, set, 1.15), INITIAL_LSYSTEM_ITERATIONS);
        let mut lengths = leg_lengths(&pair);
        lengths.sort_by_key(Vec::len);
        assert!(
            lengths.len() == 4
                && lengths[..2].iter().all(|leg| close(leg, &[0.8]))
                && lengths[2..].iter().all(|leg| close(leg, &[0.4, 0.4])),
            "{set}: {lengths:?}"
        );
        assert_eq!(pair.num_outputs, before.num_outputs + 2, "{set}");
        assert_eq!(feet(&pair), feet(&before), "{set}");
    }

    let split = body(&with_both(skink, "segs", 1.15), INITIAL_LSYSTEM_ITERATIONS);
    let halves = leg_lengths(&split);
    assert_eq!(halves.len(), 4);
    assert!(
        halves.iter().all(|leg| close(leg, &[0.4, 0.4])),
        "{halves:?}"
    );
    let tall = |derived: &DerivedBody| {
        let aabb = derived.blueprint.aabb(spawn_rotation());
        aabb.max.y - aabb.min.y
    };
    assert!(
        (tall(&split) - tall(&before)).abs() < 1e-5,
        "{} m high, {} m before",
        tall(&split),
        tall(&before)
    );
    assert_eq!(kneed_legs(&split.blueprint), 4);
    assert_eq!(split.num_outputs, before.num_outputs + 4);
    assert_eq!(feet(&split), feet(&before));
    for ranges in leg_hinge_ranges(&split) {
        assert_eq!(ranges.len(), 2, "a hip and a knee");
        let (hip, knee) = (ranges[0], ranges[1]);
        assert!(
            (hip.0 + 0.7).abs() < 1e-5 && (hip.1 - 0.7).abs() < 1e-5,
            "{hip:?}"
        );
        assert!(
            (knee.0 + 0.1).abs() < 1e-5 && (knee.1 - 0.1).abs() < 1e-5,
            "{knee:?}"
        );
    }
    // The knee's range is a constant of its own.
    let wider = with_constant(&with_both(skink, "segs", 1.15), "bend", 4.0);
    for ranges in leg_hinge_ranges(&body(&wider, INITIAL_LSYSTEM_ITERATIONS)) {
        assert!((ranges[1].1 - 0.4).abs() < 1e-5, "{ranges:?}");
    }

    // A tenth less changes nothing; twice as much splits each leg in three.
    let fewer = body(&with_both(skink, "segs", 0.9), INITIAL_LSYSTEM_ITERATIONS);
    assert_eq!(build_of(&fewer), build_of(&before));
    let thrice = body(&with_both(skink, "segs", 2.0), INITIAL_LSYSTEM_ITERATIONS);
    for lengths in leg_lengths(&thrice) {
        assert_eq!(lengths.len(), 3);
        assert!(
            lengths.iter().all(|l| (l - 0.8 / 3.0).abs() < 1e-5),
            "{lengths:?}"
        );
    }
    assert_eq!(leg_lengths(&thrice).len(), 4);
    assert!((tall(&thrice) - tall(&before)).abs() < 1e-5);
}

/// The axiom bounds what the physics cannot bear and what a body could not
/// finish: however far a constant drifts, the trunk is no thinner than
/// 0.3 m, a hip turns no further than 0.75 rad either way, the trunk's
/// joints 1.2 rad, a knee 1 rad, a leg has three segments at most and the
/// trunk six.
#[test]
fn the_axiom_bounds_what_a_constant_may_do() {
    let skink = MORPHOLOGY_POOL[0];
    let trunk_radii = |source: &str| -> Vec<f32> {
        body(source, INITIAL_LSYSTEM_ITERATIONS)
            .blueprint
            .modules
            .values()
            .filter(|m| m.transform.0.z.abs() < 1e-3)
            .filter_map(|m| match m.shape {
                symbios_robot::ShapePrimitive::Capsule { radius, .. } => Some(radius),
                _ => None,
            })
            .collect()
    };
    assert!(trunk_radii(skink).iter().all(|r| (r - 0.36).abs() < 1e-5));
    let thin = with_constant(skink, "girth", 0.5);
    assert!(trunk_radii(&thin).iter().all(|r| (r - 0.3).abs() < 1e-5));

    let wide = with_both(&with_both(skink, "fore", 3.0), "aft", 3.0);
    for ranges in leg_hinge_ranges(&body(&wide, INITIAL_LSYSTEM_ITERATIONS)) {
        assert_eq!(ranges.len(), 1);
        assert!(
            close(&[ranges[0].0, ranges[0].1], &[-0.75, 0.75]),
            "{ranges:?}"
        );
    }
    let loose = with_constant(&with_both(skink, "segs", 1.15), "bend", 30.0);
    for ranges in leg_hinge_ranges(&body(&loose, INITIAL_LSYSTEM_ITERATIONS)) {
        assert!(
            close(&[ranges[1].0, ranges[1].1], &[-1.0, 1.0]),
            "{ranges:?}"
        );
    }
    let before = trunk_hinge_ranges(&body(skink, INITIAL_LSYSTEM_ITERATIONS));
    assert_eq!(before.len(), 2);
    assert!(
        before.iter().all(|r| close(&[r.0, r.1], &[-0.5, 0.5])),
        "{before:?}"
    );
    let bendy = with_constant(&with_constant(skink, "yawl", 5.0), "yawr", 4.0);
    let after = trunk_hinge_ranges(&body(&bendy, INITIAL_LSYSTEM_ITERATIONS));
    assert!(
        after.iter().all(|r| close(&[r.0, r.1], &[-1.2, 1.2])),
        "{after:?}"
    );

    // A leg has three segments at most, and one at least.
    let many = with_both(skink, "segs", 9.0);
    let lengths = leg_lengths(&body(&many, INITIAL_LSYSTEM_ITERATIONS));
    assert_eq!(lengths.len(), 4);
    assert!(lengths.iter().all(|leg| leg.len() == 3), "{lengths:?}");
    let none = with_both(skink, "segs", 0.1);
    let lengths = leg_lengths(&body(&none, INITIAL_LSYSTEM_ITERATIONS));
    assert_eq!(lengths.len(), 4);
    assert!(lengths.iter().all(|leg| close(leg, &[0.8])), "{lengths:?}");

    // The trunk has six segments at most, however many steps it gets, and one
    // at least.
    let long = with_constant(skink, "trunk", 9.0);
    let trunk = trunk_hinge_ranges(&body(&long, 9));
    assert_eq!(trunk.len(), 6);
    let short = with_constant(skink, "trunk", 0.1);
    let trunk = trunk_hinge_ranges(&body(&short, INITIAL_LSYSTEM_ITERATIONS));
    assert_eq!(trunk.len(), 1);
}

/// How far from the body's midline each part off it sits (m): the legs,
/// which hang straight down from their hips.
fn hips(derived: &DerivedBody) -> Vec<f32> {
    let parts = derived.blueprint.modules.values();
    parts
        .map(|m| m.transform.0.z.abs())
        .filter(|z| *z > 1e-3)
        .collect()
}

/// The way from the trunk to a hip builds no part, so the axiom bounds it:
/// a leg hangs `reach` out from the trunk's axis, but no further than a
/// quarter of a metre beyond where it would touch the trunk's flank (the
/// trunk's radius and the leg's). Unbounded, the reach grew past two metres
/// and the legs hung in the air beside the body. The plans start inside the
/// bound, so it changes no starting body, and a reach can still shrink.
#[test]
fn a_hip_stays_by_the_trunks_flank() {
    let all_at = |source: &str, want: f32| {
        let hips = hips(&body(source, INITIAL_LSYSTEM_ITERATIONS));
        assert_eq!(hips.len(), 4, "{hips:?}");
        assert!(
            hips.iter().all(|z| (z - want).abs() < 1e-5),
            "{hips:?} for {want}"
        );
    };
    for ((_, source), reach) in stiff_plans().zip([0.8, 0.8, 0.7]) {
        all_at(source, reach);
        // The trunk's radius 0.36, the leg's 0.2, and a quarter of a metre.
        all_at(&with_both(source, "reach", 3.0), 0.81);
        all_at(&with_both(source, "reach", 0.5), reach / 2.0);
    }
    let skink = MORPHOLOGY_POOL[0];
    let far = with_both(skink, "reach", 3.0);
    // A thicker trunk or leg carries the hip further out with it.
    all_at(&with_constant(&far, "girth", 1.5), 0.99);
    all_at(&with_both(&far, "shank", 1.5), 0.91);
    // The trunk the bound counts is the one the body has, 0.3 m at least:
    // under a thin trunk the skink's own reach is already too far.
    all_at(&with_constant(skink, "girth", 0.5), 0.75);
}

/// A fresh body has a step in hand or more: the insect is whole after six
/// steps, the others after four, and a step before that each still lacks its
/// hind feet's sensors (they arrive a step after the leg they end).
#[test]
fn every_plan_is_whole_a_step_before_the_lab_derives_it() {
    for (name, source) in plans() {
        let whole = if name == "Insect" { 6 } else { 4 };
        assert!(whole < INITIAL_LSYSTEM_ITERATIONS);
        let ours = body(source, INITIAL_LSYSTEM_ITERATIONS);
        let earlier = body(source, whole);
        assert_eq!(build_of(&earlier), build_of(&ours), "{name}");
        let too_early = body(source, whole - 1);
        assert_eq!(too_early.num_outputs, ours.num_outputs, "{name}");
        assert_eq!(feet(&too_early) + 2, feet(&ours), "{name}");
    }
}

/// A condition holds one comparison: the L-system writes an AND back in a
/// form it cannot read, and the lab stores bodies as written back.
#[test]
fn a_plans_conditions_hold_one_comparison() {
    for (name, source) in plans() {
        let system = System::from_source(source).expect("the plan parses");
        for rule in system.rules.values().flatten() {
            let ops = rule.condition.iter().flatten();
            let comparisons = ops
                .clone()
                .filter(|op| matches!(op, Op::Gt | Op::Lt | Op::Ge | Op::Le | Op::Eq | Op::Ne))
                .count();
            assert_eq!(
                comparisons, 1,
                "{name}: a condition compares {comparisons} times"
            );
            assert!(
                !ops.clone()
                    .any(|op| matches!(op, Op::And | Op::Or | Op::Not)),
                "{name}: a condition joins comparisons"
            );
        }
        // And the plan is what the lab stores: written back and read again,
        // it is the same text.
        let stored = system.to_source();
        let again = System::from_source(&stored).expect("the stored plan parses");
        assert_eq!(again.to_source(), stored, "{name}");
    }
}

/// A pair of legs leans, splays and twists by constants of its own, and the
/// pairs behind it by theirs: a fifth more `splay` turns both front hips 12
/// degrees outward, mirrored, and leaves the hind legs hanging.
#[test]
fn each_set_of_legs_has_measures_of_its_own() {
    let skink = MORPHOLOGY_POOL[0];
    // The way each foot points, as spawned, front pair first.
    let ways = |source: &str| -> Vec<bevy::math::Vec3> {
        let derived = body(source, INITIAL_LSYSTEM_ITERATIONS);
        let spawned = spawn_rotation();
        let mut feet: Vec<(bevy::math::Vec3, bevy::math::Vec3)> = derived
            .blueprint
            .modules
            .values()
            .filter(|m| m.sensors.iter().any(|s| s.sensor_type == SensorType::Touch))
            .map(|m| {
                let way = spawned * m.transform.1 * bevy::math::Vec3::Y;
                (spawned * m.transform.0, way)
            })
            .collect();
        feet.sort_by(|(a, _), (b, _)| b.x.total_cmp(&a.x));
        feet.into_iter().map(|(_, way)| way).collect()
    };
    let down = |way: &bevy::math::Vec3| way.y < -0.9999;
    assert!(ways(skink).iter().all(down), "{:?}", ways(skink));
    for (constant, front) in [("splay", true), ("splay2", false)] {
        let ways = ways(&with_constant(skink, constant, 1.2));
        let (turned, hanging) = if front {
            (&ways[..2], &ways[2..])
        } else {
            (&ways[2..], &ways[..2])
        };
        assert!(hanging.iter().all(down), "{constant}: {ways:?}");
        let sine = 12f32.to_radians().sin();
        assert!(
            turned.iter().all(|way| (way.z.abs() - sine).abs() < 1e-3)
                && turned[0].z * turned[1].z < 0.0,
            "{constant}: {ways:?}"
        );
    }
    let leaning = ways(&with_constant(skink, "lean", 1.2));
    assert!(
        leaning[0].x.abs() > 0.1 && (leaning[0].x - leaning[1].x).abs() < 1e-3,
        "{leaning:?}"
    );
}

/// The insect stands on six legs with a knee each: a thigh out and up from
/// the hip, a shin straight down. Its hips lift the legs (they turn about the
/// way it walks) and its knees swing them (they turn about the way across).
#[test]
fn the_insect_lifts_its_hips_and_swings_its_knees() {
    let insect = body(MORPHOLOGY_POOL[3], INITIAL_LSYSTEM_ITERATIONS);
    let bp = &insect.blueprint;
    assert_eq!(insect.num_outputs, 15);
    let (leg_of, spawned) = (legs(bp), spawn_rotation());
    let footed: Vec<_> = bp
        .modules
        .iter()
        .filter(|(_, m)| m.sensors.iter().any(|s| s.sensor_type == SensorType::Touch))
        .map(|(&id, _)| id)
        .collect();
    // The tail is a chain of its own, without a foot.
    let on_a_leg = |id| {
        let leg = leg_of.get(id);
        leg.is_some() && footed.iter().any(|foot| leg_of.get(foot) == leg)
    };
    let (mut hips, mut knees) = (0, 0);
    for joint in &bp.joints {
        let JointType::Hinge { axis } = joint.joint_type else {
            continue;
        };
        if !on_a_leg(&joint.child_id) {
            continue;
        }
        let (parent, child) = (&bp.modules[&joint.parent_id], &bp.modules[&joint.child_id]);
        let turns_about = spawned * parent.transform.1 * axis;
        let way = spawned * child.transform.1 * bevy::math::Vec3::Y;
        if footed.contains(&joint.child_id) {
            knees += 1;
            assert!(
                turns_about.z.abs() > 0.999,
                "a knee turns about {turns_about}"
            );
            assert!(way.y < -0.999, "a shin points along {way}");
        } else {
            hips += 1;
            assert!(
                turns_about.x.abs() > 0.999,
                "a hip turns about {turns_about}"
            );
            assert!((way.y + 0.5).abs() < 1e-3, "a thigh points along {way}");
        }
    }
    assert_eq!((hips, knees), (6, 6));
}

/// The scout brings the lab's ultrasonic eye into the gene pool, on a stalk
/// that reaches out past the head and looks forward and down; the eel brings
/// its slider, along the trunk and within the range given for it. Apart
/// from the eye the scout is the skink.
#[test]
fn the_scout_sees_and_the_eel_slides() {
    let skink = body(MORPHOLOGY_POOL[0], INITIAL_LSYSTEM_ITERATIONS);
    let scout = body(MORPHOLOGY_POOL[1], INITIAL_LSYSTEM_ITERATIONS);
    let eyes = gazes(&scout.blueprint, SensorType::Ultrasonic);
    assert_eq!(eyes.len(), 1);
    assert!(
        eyes[0].x > 0.5 && eyes[0].y < -0.5,
        "the eye looks along {}",
        eyes[0]
    );
    assert_eq!(scout.num_outputs, skink.num_outputs);
    assert_eq!(
        scout.blueprint.modules.len(),
        skink.blueprint.modules.len() + 1
    );
    assert_eq!(count_sensors(&skink.blueprint, SensorType::Ultrasonic), 0);
    // The stalk's far end lies outside the head: further from the head's
    // centre than its radius.
    let spawned = bevy::math::Quat::from_rotation_x(-std::f32::consts::PI);
    let head = scout
        .blueprint
        .root_module
        .and_then(|id| scout.blueprint.modules.get(&id));
    let head = head.expect("the scout has a head");
    let stalk = scout
        .blueprint
        .modules
        .values()
        .find(|m| {
            m.sensors
                .iter()
                .any(|s| s.sensor_type == SensorType::Ultrasonic)
        })
        .expect("the eye is mounted on a part");
    let eye = &stalk.sensors[0];
    let eye_at = stalk.transform.0 + stalk.transform.1 * eye.local_position;
    let reach = spawned * (eye_at - head.transform.0);
    assert!(
        reach.length() > 0.52 + 0.1 && reach.x > 0.5,
        "the eye sits at {reach}"
    );

    let eel = body(MORPHOLOGY_POOL[2], INITIAL_LSYSTEM_ITERATIONS);
    assert_eq!(slider_ranges(&eel.blueprint), vec![(-0.2, 0.2)]);
}

/// What breeding's body mutation makes of each plan, over 300 mutants: few
/// are lost (no body, or too few motors to be scored) and a fair share come
/// out with another build (measured over 20 000: 2 percent lost; of the
/// skink's 15 rebuilt, of which 7 with a third pair of legs and 6 with knees in
/// one pair; of the insect's 6, half of them with a fourth pair). Six
/// of the first catalogue's eight walkers changed their build in under one
/// mutant in a hundred.
#[test]
fn mutation_rebuilds_a_plan_without_losing_it() {
    const MUTANTS: usize = 300;
    for (name, source) in plans() {
        let mut rng = Pcg64::seed_from_u64(7);
        let parent = genotype(source, &mut rng);
        let before = scorable(&parent).expect("the plan is scorable");
        let (mut lost, mut rebuilt) = (0, 0);
        for _ in 0..MUTANTS {
            let mut child = parent.clone();
            child.mutate_body(&mut rng, 0.3);
            match scorable(&child) {
                None => lost += 1,
                Some(after) => rebuilt += usize::from(build_of(&after) != build_of(&before)),
            }
        }
        assert!(
            lost * 100 <= MUTANTS * 8,
            "{name}: {lost} of {MUTANTS} mutants lost"
        );
        assert!(
            rebuilt * 100 >= MUTANTS * 4,
            "{name}: only {rebuilt} of {MUTANTS} rebuilt"
        );
    }
}

/// A leg gains parts only by splitting, and a split leg is as long as it
/// was: among 3000 mutants of each plan hardly one has a chain of several
/// parts, one its parent has no like of, that is longer than a leg may be
/// (`leg`, which one mutation stretches by a fifth at most). The few there
/// are come of a part mutation sets into a rule, or of two of a rule's
/// modules swapped. A count-down these plans replaced, a subtraction, gave
/// 1.5 percent of the mutants legs of two to four whole segments: its sign
/// had flipped.
#[test]
fn no_mutation_lengthens_a_leg_by_adding_parts() {
    const MUTANTS: usize = 3000;
    /// One mutation scales a constant by up to a fifth.
    const STRETCH: f32 = 1.25;
    let long = |chain: &[f32]| chain.iter().sum::<f32>();
    for (name, source) in plans() {
        let mut rng = Pcg64::seed_from_u64(11);
        let parent = genotype(source, &mut rng);
        let before = scorable(&parent).expect("the plan is scorable");
        let longest_leg = leg_lengths(&before)
            .iter()
            .map(|leg| long(leg))
            .fold(0.0, f32::max);
        let mut lengthened = 0;
        for _ in 0..MUTANTS {
            let mut child = parent.clone();
            child.mutate_body(&mut rng, 0.3);
            let Some(after) = scorable(&child) else {
                continue;
            };
            // Each of the parent's chains stands for one of the child's: a
            // tail a longer trunk carries along is no leg that grew, but a
            // leg grown to the tail's measures is.
            let mut had = chain_lengths(&before, false);
            let grew = chain_lengths(&after, false).iter().any(|chain| {
                let like = had.iter().position(|theirs| {
                    theirs.len() == chain.len()
                        && long(chain) <= STRETCH * long(theirs)
                        && long(theirs) <= STRETCH * long(chain)
                });
                match like {
                    Some(found) => {
                        had.swap_remove(found);
                        false
                    }
                    None => chain.len() > 1 && long(chain) > STRETCH * longest_leg,
                }
            });
            lengthened += usize::from(grew);
        }
        assert!(
            lengthened * 1000 <= MUTANTS,
            "{name}: {lengthened} of {MUTANTS} mutants have a leg more parts made longer"
        );
    }
}

/// Nothing wakes a finished limb. Mutation copies rules and flips
/// comparisons, and a copy of the limb rule that grows where `n < z` once
/// matched every finished limb and every limb told to have no segments: a
/// skink of 41 parts at four steps, of more than the lab takes at five. A
/// finished limb's count is the end mark itself, which is neither above it
/// nor below, so with such a copy each plan is the body it was, split legs
/// and all. The condition holds no number mutation could nudge.
#[test]
fn a_flipped_copy_of_the_limb_rule_wakes_no_finished_limb() {
    for (name, source) in plans() {
        let rule = source
            .lines()
            .find(|line| line.starts_with("H("))
            .expect("the limb rule");
        assert!(rule.contains(" : n > z -> "), "{name}: {rule}");
        let copies = format!(
            "0.5 : {rule}\n0.5 : {}",
            rule.replace(" : n > z -> ", " : n < z -> ")
        );
        let flipped = source.replace(rule, &copies);
        for plan in [flipped.clone(), with_both(&flipped, "segs", 1.15)] {
            let ours = if plan == flipped {
                source.to_string()
            } else {
                with_both(source, "segs", 1.15)
            };
            for steps in 3..=INITIAL_LSYSTEM_ITERATIONS + 1 {
                assert_eq!(
                    build_of(&body(&plan, steps)),
                    build_of(&body(&ours, steps)),
                    "{name} at {steps} steps"
                );
            }
        }

        let system = System::from_source(source).expect("the plan parses");
        let limb = system.interner.resolve_id("H").expect("the limb's symbol");
        for rule in &system.rules[&limb] {
            let condition = rule.condition.as_ref().expect("a condition");
            assert!(
                !condition.iter().any(|op| matches!(op, Op::Push(_))),
                "{name}: the limb rule's condition holds a number"
            );
        }
    }
}

/// The skink as it was written while limbs counted in hundredths, under the
/// rule names `L` and `Y`: a robot kept from then is of this kind.
const FORMER_SKINK: &str = "#define head 0.52\n\
#define trunk 2.75\n\
#define link 1.2\n\
#define girth 0.36\n\
#define leg 0.8\n\
#define segs 1.35\n\
#define shank 0.2\n\
#define reach 0.8\n\
#define yawl 0.5\n\
#define yawr 0.5\n\
#define fore 0.7\n\
#define aft 0.7\n\
#define bend 0.1\n\
omega: O(head) Si f(0 - head) -(270) L(trunk / link * 100, link, max(girth, 0.3), \
min(yawl, 1.2), min(yawr, 1.2), min(yawl, 1.2), min(yawr, 1.2), 1000, \
min(3, max(1, round(segs))) * 100, leg / min(3, max(1, round(segs))), shank, reach, \
min(fore, 0.75), min(aft, 0.75), min(bend, 1), min(bend, 1), 0)\n\
L(n, m, r, dl, dh, fl, fh, k, c, a, b, w, el, eh, gl, gh, k2) : n > 50 -> \
[ &(90) f(w) &(-90) -(90) /(90) L(c, a, b, el, eh, gl, gh, k2, 0, 0, 0, 0, 0, 0, 0, 0, 1000) ] \
[ &(-90) f(w) &(90) -(90) /(90) L(c, a, b, el, eh, gl, gh, k2, 0, 0, 0, 0, 0, 0, 0, 0, 1000) ] \
Jl(-dl, dh, 4000, 5) J K(m, r) Y(n, k) \
L(n - 100, m, r, fl, fh, fl, fh, k, c, a, b, w, el, eh, gl, gh, k2)\n\
Y(n, k) : max(n, k) <= 150 -> St";

/// The skink as it was written while every leg had the same measures, under
/// the rule names `G` and `T`.
const SKINK_OF_LIKE_LEGS: &str = "#define head 0.52\n\
#define trunk 2.75\n\
#define link 1.2\n\
#define girth 0.36\n\
#define leg 0.8\n\
#define segs 1.35\n\
#define shank 0.2\n\
#define reach 0.8\n\
#define yawl 0.5\n\
#define yawr 0.5\n\
#define fore 0.7\n\
#define aft 0.7\n\
#define bend 0.1\n\
omega: O(head) Si f(0 - head) -(270) G(10 ^ (2 ^ min(6, max(1, round(trunk / link)))), \
10, link, max(girth, 0.3), \
min(yawl, 1.2), \
min(yawr, 1.2), \
min(yawl, 1.2), \
min(yawr, 1.2), \
1000, 10 ^ (2 ^ min(3, max(1, round(segs)))), \
leg / min(3, max(1, round(segs))), \
shank, min(reach, max(girth, 0.3) + shank + 0.25), \
min(fore, 0.75), \
min(aft, 0.75), \
min(bend, 1), \
min(bend, 1), \
0)\n\
G(n, z, m, r, dl, dh, fl, fh, k, c, a, b, w, el, eh, gl, gh, k2) : n > z -> \
[ &(90) f(w) &(-90) -(90) /(90) G(c, z, a, b, el, eh, gl, gh, k2, z, 0, 0, 0, 0, 0, 0, 0, 1000) ] \
[ &(-90) f(w) &(90) -(90) /(90) G(c, z, a, b, el, eh, gl, gh, k2, z, 0, 0, 0, 0, 0, 0, 0, 1000) ] Jl(-dl, dh, 4000, 5) J K(m, r) T(n, k) G(sqrt(n), \
z, m, r, fl, fh, fl, fh, k, c, a, b, w, el, eh, gl, gh, k2)\n\
T(n, k) : max(n, k) <= 300 -> St";

/// A robot kept from before the rules were renamed still breeds with these
/// plans. A child takes each rule from one parent or the other by its
/// symbol, and each grammar hands its rules other parameters: under one name, half the
/// children would pair an axiom with a rule that cannot read its counts.
/// Under names of their own each child is a whole skink, of its first
/// parent's kind, with the other's rules riding along unused.
#[test]
fn a_robot_kept_from_before_breeds_with_these_plans() {
    let mut rng = Pcg64::seed_from_u64(19);
    let ours = genotype(MORPHOLOGY_POOL[0], &mut rng);
    let skink = build_of(&scorable(&ours).expect("the skink is scorable"));
    for (former, rule) in [(FORMER_SKINK, "L("), (SKINK_OF_LIKE_LEGS, "G(")] {
        let former = genotype(former, &mut rng);
        assert_eq!(
            build_of(&scorable(&former).expect("the former skink is scorable")),
            skink
        );
        for (first, second, kind) in [(&ours, &former, "H("), (&former, &ours, rule)] {
            for _ in 0..20 {
                let child = first.body_child(second, 0.0, &mut rng);
                let grown = scorable(&child).expect("the child is scorable");
                assert_eq!(build_of(&grown), skink);
                let axiom = child.morphology.lines().find(|l| l.starts_with("omega"));
                assert!(axiom.is_some_and(|axiom| axiom.contains(kind)), "{axiom:?}");
            }
        }
    }
}

/// Every plan grows its limbs by the same two rules, so a child of any two
/// plans is one of the family: a body the lab can score, on at least four
/// legs, stiff ones unless a parent has knees.
#[test]
fn any_two_plans_cross_into_one_of_the_family() {
    let mut rng = Pcg64::seed_from_u64(13);
    for (a_name, a) in plans() {
        for (b_name, b) in plans() {
            let (pa, pb) = (genotype(a, &mut rng), genotype(b, &mut rng));
            for _ in 0..10 {
                let child = pa.body_child(&pb, 0.0, &mut rng);
                let Some(grown) = scorable(&child) else {
                    panic!("{a_name} x {b_name}: the child is lost");
                };
                assert!(
                    feet(&grown) >= 4,
                    "{a_name} x {b_name}: {} feet",
                    feet(&grown)
                );
                if a_name != "Insect" && b_name != "Insect" {
                    assert_eq!(kneed_legs(&grown.blueprint), 0, "{a_name} x {b_name}");
                }
            }
        }
    }
}

/// A child takes each constant whole from one parent or the other, so what
/// a threshold grew is inherited or it is not: of the children of a skink
/// whose front legs have split and one whose legs have not, about half have
/// two knees and the rest none. (Averaged, as constants once were, `segs` came
/// out at 1.45 in every child and no child had a knee.)
#[test]
fn a_child_inherits_a_knee_whole_or_not_at_all() {
    let mut rng = Pcg64::seed_from_u64(17);
    let plain = genotype(MORPHOLOGY_POOL[0], &mut rng);
    let split = genotype(&with_constant(MORPHOLOGY_POOL[0], "segs", 1.15), &mut rng);
    let mut kneed = 0;
    for pair in [(&split, &plain), (&plain, &split)] {
        for _ in 0..40 {
            let child = pair.0.body_child(pair.1, 0.0, &mut rng);
            let grown = scorable(&child).expect("the child is scorable");
            let knees = kneed_legs(&grown.blueprint);
            assert!(knees == 0 || knees == 2, "{knees} knees");
            kneed += usize::from(knees == 2);
        }
    }
    assert!((25..=55).contains(&kneed), "{kneed} of 80 children kneed");
}

/// The plan the desktop app loads from `assets/morphologies/` joins the
/// gene pool there, so it starts as the skink: the same body, held to what
/// the plans are held to.
#[test]
fn the_example_plan_starts_as_the_skink() {
    let example = include_str!("../assets/morphologies/example_walker.lsys");
    let (ours, skink) = (
        body(example, INITIAL_LSYSTEM_ITERATIONS),
        body(MORPHOLOGY_POOL[0], INITIAL_LSYSTEM_ITERATIONS),
    );
    assert_eq!(ours.blueprint.modules.len(), skink.blueprint.modules.len());
    assert_eq!(ours.num_outputs, skink.num_outputs);
    let mass = |derived: &DerivedBody| {
        derived
            .blueprint
            .modules
            .values()
            .map(|m| m.mass)
            .sum::<f32>()
    };
    assert!((mass(&ours) - mass(&skink)).abs() < 1e-3);
    let rules = |source: &str| {
        let system = System::from_source(source).expect("parses").to_source();
        system
            .lines()
            .filter(|line| !line.starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(rules(example), rules(MORPHOLOGY_POOL[0]));
}

#[test]
fn mutated_morphology_still_parses() {
    use symbios::system::mutate::MutationConfig;

    let mut rng = Pcg64::seed_from_u64(42);

    let mut system = System::from_source(MORPHOLOGY_POOL[0]).expect("valid source");
    let config = MutationConfig {
        constant_rate: 0.5,
        constant_strength: 0.3,
        gaussian_jitter_scale: 0.3,
        gaussian_jitter_rate: 0.5,
        ..MutationConfig::default()
    };

    // Run mutation 10 times and verify each result is still parseable
    for i in 0..10 {
        system.mutate_with_rng(&mut rng, &config);
        let source = system.to_source();
        let result = System::from_source(&source);
        assert!(
            result.is_ok(),
            "Mutation round {} produced unparseable source: {}",
            i,
            source
        );
    }
}
