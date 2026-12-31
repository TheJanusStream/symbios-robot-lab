//! The ground robots walk on: the flat arena floor, or a patch of rough,
//! hilly or stepped ground laid over it, generated afresh each generation
//! from the run's seed and the generation. Every generation walks new ground,
//! so no gait wins by fitting one patch, and runs with the same seed walk the
//! same grounds. The windowed app draws the patch from the same height map.

use crate::core::config::{LabConfig, Terrain};
use crate::core::population::Population;
use crate::simulation::clock::GenerationClock;
use crate::simulation::collision::arena_layers;
use crate::simulation::rng::{LabRng, generation_seed};
use avian3d::prelude::*;
use bevy::prelude::*;
use bevy_symbios_ground::{FbmNoise, HeightMap, TerrainGenerator, build_heightfield_collider};

/// The patch's side (m), from its first sample to its last: a square centred
/// on the origin, wider than the spawn grid of the largest population (100
/// robots, 100 m) plus the furthest walks.
const PATCH_EXTENT: f32 = 192.0;
/// Width (m) of the band along the patch's edge over which it eases down to
/// the floor.
const EDGE_FADE: f32 = 16.0;

/// How a terrain's patch is generated.
struct Relief {
    shape: Shape,
    /// The highest the patch rises (m).
    height: f32,
    /// Samples a metre: what lies between two is a slope.
    fineness: usize,
}

enum Shape {
    /// Bumps of noise.
    Noise {
        /// Noise cells across the patch: its features are about
        /// `PATCH_EXTENT / cells` metres across.
        cells: f32,
        /// Octaves of noise, each twice as fine and `persistence` as tall.
        octaves: u32,
        persistence: f32,
    },
    /// Square tiles `side` metres across, each level and at a height of its
    /// own, evenly drawn.
    Tiles { side: f32 },
}

impl Relief {
    /// Samples along each side of the patch.
    fn samples(&self) -> usize {
        PATCH_EXTENT as usize * self.fineness + 1
    }

    /// Metres between samples.
    fn spacing(&self) -> f32 {
        1.0 / self.fineness as f32
    }

    /// The patch's heights as shares of the highest, before its edges ease
    /// down to the floor.
    fn shares(&self, seed: u64) -> HeightMap {
        let mut map = HeightMap::new(self.samples(), self.samples(), self.spacing());
        match self.shape {
            Shape::Noise {
                cells,
                octaves,
                persistence,
            } => {
                FbmNoise {
                    seed,
                    octaves,
                    persistence,
                    lacunarity: 2.0,
                    base_frequency: cells,
                }
                .generate(&mut map);
                map.normalize();
            }
            Shape::Tiles { side } => {
                let tile = |sample: usize| (sample as f32 * self.spacing() / side) as u64;
                for z in 0..self.samples() {
                    for x in 0..self.samples() {
                        map.set(x, z, tile_share(seed, tile(x), tile(z)));
                    }
                }
            }
        }
        map
    }
}

/// How high the tile in column `x` and row `z` lies, as a share of the
/// highest: its place and the seed, mixed (splitmix64's finisher).
fn tile_share(seed: u64, x: u64, z: u64) -> f32 {
    let mut h =
        seed ^ x.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ z.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    (h >> 40) as f32 / (1u64 << 24) as f32
}

fn relief(terrain: Terrain) -> Option<Relief> {
    match terrain {
        Terrain::Flat => None,
        // Bumps about 2 m across, with finer unevenness on them.
        Terrain::Rough => Some(Relief {
            shape: Shape::Noise {
                cells: 96.0,
                octaves: 3,
                persistence: 0.5,
            },
            height: 0.2,
            fineness: 1,
        }),
        // Hills about 40 m across, with gentler rises on their flanks.
        Terrain::Hilly => Some(Relief {
            shape: Shape::Noise {
                cells: 5.0,
                octaves: 4,
                persistence: 0.4,
            },
            height: 3.0,
            fineness: 1,
        }),
        // Tiles about as long as a robot's stride, their edges a third of a
        // metre wide.
        Terrain::Steps => Some(Relief {
            shape: Shape::Tiles { side: 1.5 },
            height: 0.2,
            fineness: 3,
        }),
    }
}

/// The seed of a generation's ground.
pub fn ground_seed(run_seed: u64, generation: usize) -> u64 {
    generation_seed(run_seed, generation, 0)
}

/// The ground under this generation's robots.
#[derive(Resource, Default)]
pub struct Ground {
    /// The patch's heights (m above the floor); `None` on flat ground.
    map: Option<HeightMap>,
    /// Metres between the patch's samples.
    spacing: f32,
    /// The terrain and seed the patch was generated from.
    built: Option<(Terrain, u64)>,
}

/// Marker for the patch's collider.
#[derive(Component)]
pub struct GroundPatch;

impl Ground {
    /// A patch of `terrain` generated from `seed`; flat ground for
    /// [`Terrain::Flat`].
    pub fn generate(terrain: Terrain, seed: u64) -> Self {
        let Some(relief) = relief(terrain) else {
            return Self::default();
        };
        let mut map = relief.shares(seed);
        for z in 0..relief.samples() {
            for x in 0..relief.samples() {
                let (u, v) = (x as f32 * relief.spacing(), z as f32 * relief.spacing());
                let edge = u.min(v).min(PATCH_EXTENT - u).min(PATCH_EXTENT - v);
                let t = (edge / EDGE_FADE).clamp(0.0, 1.0);
                let fade = t * t * (3.0 - 2.0 * t);
                let height = map.get(x, z) * relief.height * fade;
                map.set(x, z, height);
            }
        }
        Self {
            map: Some(map),
            spacing: relief.spacing(),
            built: Some((terrain, seed)),
        }
    }

    /// The ground's height (m) at world `(x, z)`: the patch's where it lies,
    /// the floor's (0) elsewhere.
    pub fn height_at(&self, x: f32, z: f32) -> f32 {
        let Some(map) = &self.map else {
            return 0.0;
        };
        let half = PATCH_EXTENT / 2.0;
        let (u, v) = (x + half, z + half);
        let on_patch = |w: f32| (0.0..=PATCH_EXTENT).contains(&w);
        if on_patch(u) && on_patch(v) {
            map.get_height_at(u, v)
        } else {
            0.0
        }
    }

    /// The highest ground (m) under the rectangle from `min` to `max` (world
    /// x and z), sampled at half the patch's spacing.
    pub fn highest_under(&self, min: Vec2, max: Vec2) -> f32 {
        if self.map.is_none() {
            return 0.0;
        }
        let step = self.spacing / 2.0;
        let steps = |span: f32| (span / step).ceil().max(1.0) as usize;
        let (nx, nz) = (steps(max.x - min.x), steps(max.y - min.y));
        let mut highest = 0.0_f32;
        for i in 0..=nx {
            for j in 0..=nz {
                let x = min.x + (max.x - min.x) * i as f32 / nx as f32;
                let z = min.y + (max.y - min.y) * j as f32 / nz as f32;
                highest = highest.max(self.height_at(x, z));
            }
        }
        highest
    }

    /// The patch's height map and the world position of its first sample,
    /// where its mesh starts; `None` on flat ground.
    pub fn patch(&self) -> Option<(&HeightMap, Vec3)> {
        let half = PATCH_EXTENT / 2.0;
        self.map
            .as_ref()
            .map(|map| (map, Vec3::new(-half, 0.0, -half)))
    }

    /// The terrain and seed the patch was generated from; `None` on flat
    /// ground.
    pub fn built(&self) -> Option<(Terrain, u64)> {
        self.built
    }
}

/// Lays the ground for the generation about to spawn (the clock stops
/// between generations): a new patch each generation on rough, hilly or
/// stepped terrain, none on flat. A terrain chosen mid-generation waits for
/// the next.
pub fn lay_ground(
    mut commands: Commands,
    config: Res<LabConfig>,
    population: Res<Population>,
    clock: Res<GenerationClock>,
    rng: Res<LabRng>,
    mut ground: ResMut<Ground>,
    patches: Query<Entity, With<GroundPatch>>,
) {
    if clock.is_running() || population.agents.is_empty() {
        return;
    }
    let wanted = relief(config.terrain).is_some().then(|| {
        (
            config.terrain,
            ground_seed(rng.seed(), population.generation),
        )
    });
    if ground.built == wanted {
        return;
    }
    for patch in &patches {
        commands.entity(patch).despawn();
    }
    *ground = match wanted {
        Some((terrain, seed)) => Ground::generate(terrain, seed),
        None => Ground::default(),
    };
    if let Some((map, _)) = ground.patch() {
        // The collider is centred on its entity, the patch on the origin.
        commands.spawn((
            GroundPatch,
            Name::new("Ground patch"),
            Transform::IDENTITY,
            RigidBody::Static,
            build_heightfield_collider(map),
            arena_layers(),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_ground_is_the_floor() {
        let ground = Ground::generate(Terrain::Flat, 1);
        assert!(ground.patch().is_none());
        assert_eq!(ground.height_at(3.0, -7.0), 0.0);
        assert_eq!(
            ground.highest_under(Vec2::splat(-5.0), Vec2::splat(5.0)),
            0.0
        );
    }

    /// The patch keeps within its terrain's height, rises somewhere in the
    /// middle and eases down to the floor at its edge.
    #[test]
    fn a_patch_stays_within_its_height_and_meets_the_floor() {
        for (terrain, height) in [
            (Terrain::Rough, 0.2),
            (Terrain::Hilly, 3.0),
            (Terrain::Steps, 0.2),
        ] {
            let ground = Ground::generate(terrain, 7);
            let (map, origin) = ground.patch().expect("a patch");
            assert_eq!(origin, Vec3::new(-96.0, 0.0, -96.0));
            let highest = map.data().iter().copied().fold(f32::MIN, f32::max);
            assert!(
                highest > 0.3 * height && highest <= height + 1e-5,
                "{terrain}: highest {highest}"
            );
            assert!(map.data().iter().all(|&h| h >= 0.0));
            for (x, z) in [(-96.0, 0.0), (96.0, 10.0), (0.0, -96.0), (200.0, 0.0)] {
                assert!(
                    ground.height_at(x, z).abs() < 1e-5,
                    "{terrain} at ({x}, {z})"
                );
            }
            let middle = ground.highest_under(Vec2::splat(-10.0), Vec2::splat(10.0));
            assert!(middle > 0.0, "{terrain}: flat in the middle");
            assert!(middle >= ground.height_at(0.0, 0.0));
        }
    }

    /// A tile is level, and its neighbours lie at heights of their own.
    #[test]
    fn stepped_ground_is_made_of_level_tiles() {
        let ground = Ground::generate(Terrain::Steps, 7);
        let mut heights = Vec::new();
        for column in 0..20 {
            // The tiles count from the patch's corner, 96 m from the middle.
            let middle = |i: i32| -96.0 + 1.5 * (54 + i) as f32 + 0.75;
            let (x, z) = (middle(column), middle(3));
            let height = ground.height_at(x, z);
            for (dx, dz) in [(-0.3, 0.0), (0.3, 0.3), (0.0, -0.3)] {
                assert!((ground.height_at(x + dx, z + dz) - height).abs() < 1e-5);
            }
            heights.push(height);
        }
        let steps = heights.windows(2).filter(|w| (w[0] - w[1]).abs() > 0.02);
        assert!(steps.count() > 10, "{heights:?}");
    }

    #[test]
    fn each_generation_walks_new_ground_and_a_seed_repeats_it() {
        let seeds: Vec<u64> = (0..50).map(|g| ground_seed(42, g)).collect();
        let mut distinct = seeds.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), seeds.len());
        assert_ne!(ground_seed(42, 0), ground_seed(43, 0));
        let a = Ground::generate(Terrain::Rough, ground_seed(42, 3));
        let b = Ground::generate(Terrain::Rough, ground_seed(42, 3));
        assert_eq!(
            a.patch().map(|(m, _)| m.data()),
            b.patch().map(|(m, _)| m.data())
        );
    }
}
