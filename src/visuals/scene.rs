//! The arena's look: light, camera and the floor's mesh.

use bevy::{post_process::bloom::Bloom, prelude::*, render::view::Tonemapping};
use bevy_panorbit_camera::PanOrbitCamera;
use bevy_symbios_ground::HeightMapMeshBuilder;
use std::f32::consts::TAU;
use symbios_robot_lab::core::config::Terrain;
use symbios_robot_lab::simulation::arena::{ArenaFloor, FLOOR_SIZE};
use symbios_robot_lab::simulation::terrain::Ground;

/// Marker for the drawn patch of terrain.
#[derive(Component)]
pub struct GroundMesh;

pub fn setup_scene(mut commands: Commands) {
    commands.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            illuminance: 10_000.0,
            ..default()
        },
        Transform::from_xyz(20.0, 50.0, 20.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        PanOrbitCamera {
            focus: Vec3::new(-25.0, 0.0, -15.0),
            yaw: Some(-TAU / 5.0),
            pitch: Some(TAU / 8.0),
            radius: Some(80.0),
            button_orbit: MouseButton::Right,
            button_pan: MouseButton::Middle,
            ..default()
        },
        Camera3d::default(),
        // Bevy's default tonemapper (TonyMcMapface) needs lookup tables the
        // lab leaves out of its bundle; this one computes its curve.
        Tonemapping::SomewhatBoringDisplayTransform,
        Bloom::NATURAL,
    ));
}

/// How much lighter than the ground's own colour the lowest and the highest
/// step are drawn: level tiles catch the light alike, so in one colour their
/// edges would hardly show.
const STEP_SHADES: [f32; 2] = [0.5, 2.6];

/// Shades a patch's vertices by their height, from [`STEP_SHADES`]' first at
/// the patch's lowest to its second at the highest.
fn shade_by_height(mesh: &mut Mesh) {
    let Some(positions) = mesh
        .attribute(Mesh::ATTRIBUTE_POSITION)
        .and_then(|positions| positions.as_float3())
    else {
        return;
    };
    let heights = positions.iter().map(|position| position[1]);
    let (low, high) = heights
        .clone()
        .fold((f32::MAX, f32::MIN), |(low, high), y| {
            (low.min(y), high.max(y))
        });
    let [dark, light] = STEP_SHADES;
    let shades: Vec<[f32; 4]> = heights
        .map(|y| {
            let shade = dark + (light - dark) * (y - low) / (high - low).max(1e-3);
            [shade, shade, shade, 1.0]
        })
        .collect();
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, shades);
}

/// Redraws the patch of terrain whenever the simulation lays new ground, from
/// the same height map as its collider; flat ground draws none.
pub fn draw_ground(
    mut commands: Commands,
    ground: Res<Ground>,
    drawn: Query<Entity, With<GroundMesh>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if !ground.is_changed() {
        return;
    }
    for entity in &drawn {
        commands.entity(entity).despawn();
    }
    let Some((map, origin)) = ground.patch() else {
        return;
    };
    let mut mesh = HeightMapMeshBuilder::new().build(map);
    if matches!(ground.built(), Some((Terrain::Steps, _))) {
        shade_by_height(&mut mesh);
    }
    commands.spawn((
        GroundMesh,
        Mesh3d(meshes.add(mesh)),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.16, 0.17, 0.2),
            perceptual_roughness: 0.9,
            ..default()
        })),
        Transform::from_translation(origin),
        Name::new("Ground patch mesh"),
    ));
}

/// Draws a plane where the simulation's floor collider has its top face
/// (`y = 0`), once the floor exists.
pub fn dress_arena_floor(
    mut commands: Commands,
    floors: Query<(), Added<ArenaFloor>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    for () in &floors {
        commands.spawn((
            Mesh3d(meshes.add(Plane3d::default().mesh().size(FLOOR_SIZE, FLOOR_SIZE))),
            MeshMaterial3d(materials.add(StandardMaterial {
                base_color: Color::srgb(0.1, 0.1, 0.15),
                perceptual_roughness: 0.8,
                ..default()
            })),
            Transform::IDENTITY,
            Name::new("Arena floor plane"),
        ));
    }
}
