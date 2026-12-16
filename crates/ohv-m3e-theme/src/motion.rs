//! Material 3 Expressive damped harmonic spring physics solver for 60–120fps GPUI animations.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MotionScheme {
    #[default]
    Expressive,
    Standard,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpringPreset {
    ExpressiveFastSpatial,
    ExpressiveDefaultSpatial,
    ExpressiveSlowSpatial,
    ExpressiveFastEffects,
    ExpressiveDefaultEffects,
    StandardFastSpatial,
    StandardDefaultSpatial,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpringSpec {
    pub stiffness: f32,
    pub damping_ratio: f32,
    pub settle_epsilon: f32,
}

impl SpringSpec {
    pub const fn new(stiffness: f32, damping_ratio: f32) -> Self {
        Self {
            stiffness,
            damping_ratio,
            settle_epsilon: 0.001,
        }
    }

    pub const fn from_preset(preset: SpringPreset) -> Self {
        match preset {
            SpringPreset::ExpressiveFastSpatial => Self::new(800.0, 0.6),
            SpringPreset::ExpressiveDefaultSpatial => Self::new(380.0, 0.8),
            SpringPreset::ExpressiveSlowSpatial => Self::new(200.0, 0.8),
            SpringPreset::ExpressiveFastEffects => Self::new(3800.0, 1.0),
            SpringPreset::ExpressiveDefaultEffects => Self::new(1600.0, 1.0),
            SpringPreset::StandardFastSpatial => Self::new(1400.0, 0.9),
            SpringPreset::StandardDefaultSpatial => Self::new(700.0, 0.9),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SpringState {
    pub value: f32,
    pub velocity: f32,
    pub target: f32,
    pub spec: SpringSpec,
}

impl SpringState {
    pub fn new(initial: f32, preset: SpringPreset) -> Self {
        Self {
            value: initial,
            velocity: 0.0,
            target: initial,
            spec: SpringSpec::from_preset(preset),
        }
    }

    pub fn set_target(&mut self, target: f32) {
        self.target = target;
    }

    pub fn is_settled(&self) -> bool {
        (self.target - self.value).abs() < self.spec.settle_epsilon
            && self.velocity.abs() < self.spec.settle_epsilon
    }

    /// Advances the spring using substepped semi-implicit Euler for stability at 60–120fps.
    pub fn step(&mut self, dt_sec: f32) -> f32 {
        let dt = dt_sec.clamp(0.0, 0.05);
        let substeps = 4usize;
        let h = dt / substeps as f32;
        let c = 2.0 * self.spec.damping_ratio * self.spec.stiffness.sqrt();

        for _ in 0..substeps {
            let force = -self.spec.stiffness * (self.value - self.target) - c * self.velocity;
            self.velocity += force * h;
            self.value += self.velocity * h;
        }

        if self.is_settled() {
            self.value = self.target;
            self.velocity = 0.0;
        }
        self.value
    }
}
