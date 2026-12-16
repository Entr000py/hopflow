//! Runtime config and scene profiles (mirrors `mic_nr.h` / engine).

use mic_nr_apm::AgcParams;

/// Default NS level: Low (`0`). Use `-1` to disable NS (HPF+AGC2 only).
pub const NS_LEVEL_DEFAULT: i32 = 0;
/// Default voice-enhance linear gain floor.
pub const VE_GAIN_FLOOR_DEFAULT: f32 = 0.95;
/// WebRTC AdaptiveDigital stock AGC profile.
pub const AGC_PROFILE_STOCK: i32 = 0;
/// Phase-3 tight AGC profile (production default).
pub const AGC_PROFILE_TIGHT: i32 = 1;
/// Natural scene: BF + APM, postfilter off (P3-A3).
pub const PROFILE_NATURAL: i32 = 0;
/// Communication scene: enables coherence postfilter and NS off (`-1`).
pub const PROFILE_COMMUNICATION: i32 = 1;

/// Per-frame processing switches and levels.
///
/// Field meanings match `MicNrConfig` in `include/mic_nr/mic_nr.h`. Prefer
/// [`Config::natural`] or [`Config::apply_profile`] over hand-rolling values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    /// When true, run the APM capture stage after beamforming/postfilter.
    pub enable_apm: bool,
    /// When true, run the dual-mic beamformer; otherwise mono-average L/R.
    pub enable_beamforming: bool,
    /// Coherence postfilter (default off for P3-A3 / Natural).
    pub enable_postfilter: bool,
    /// Optional voice enhance stage after APM.
    pub enable_voice_enhance: bool,
    /// `-1` = NS off; `0..=3` = Low…VeryHigh. Out-of-range falls back to default.
    pub ns_level: i32,
    /// Linear VE gain floor in `(0, 1]`; invalid values fall back to default.
    pub ve_gain_floor: f32,
    /// [`AGC_PROFILE_STOCK`] or [`AGC_PROFILE_TIGHT`].
    pub agc_profile: i32,
}

impl Default for Config {
    fn default() -> Self {
        Self::natural()
    }
}

impl Config {
    /// Production Natural / P3-A3 defaults (BF + APM, postfilter off).
    pub fn natural() -> Self {
        Self {
            enable_apm: true,
            enable_beamforming: true,
            enable_postfilter: false,
            enable_voice_enhance: false,
            ns_level: NS_LEVEL_DEFAULT,
            ve_gain_floor: VE_GAIN_FLOOR_DEFAULT,
            agc_profile: AGC_PROFILE_TIGHT,
        }
    }

    /// Apply a scene preset (`PROFILE_NATURAL` or `PROFILE_COMMUNICATION`).
    pub fn apply_profile(&mut self, profile: i32) {
        self.enable_apm = true;
        self.enable_beamforming = true;
        self.enable_voice_enhance = false;
        self.ve_gain_floor = VE_GAIN_FLOOR_DEFAULT;
        self.agc_profile = AGC_PROFILE_TIGHT;
        if profile == PROFILE_COMMUNICATION {
            self.enable_postfilter = true;
            self.ns_level = -1;
        } else {
            self.enable_postfilter = false;
            self.ns_level = NS_LEVEL_DEFAULT;
        }
    }

    /// Clamp / sanitize NS level for the APM backend.
    pub fn resolve_ns_level(&self) -> i32 {
        if self.ns_level < -1 || self.ns_level > 3 {
            NS_LEVEL_DEFAULT
        } else {
            self.ns_level
        }
    }

    /// Clamp / sanitize VE gain floor.
    pub fn resolve_ve_gain_floor(&self) -> f32 {
        if !(self.ve_gain_floor > 0.0) || self.ve_gain_floor > 1.0 {
            VE_GAIN_FLOOR_DEFAULT
        } else {
            self.ve_gain_floor
        }
    }

    /// Clamp / sanitize AGC profile id.
    pub fn resolve_agc_profile(&self) -> i32 {
        if self.agc_profile != AGC_PROFILE_STOCK && self.agc_profile != AGC_PROFILE_TIGHT {
            AGC_PROFILE_TIGHT
        } else {
            self.agc_profile
        }
    }

    /// Map the resolved AGC profile to APM parameters.
    pub fn agc_params(&self) -> AgcParams {
        if self.resolve_agc_profile() == AGC_PROFILE_TIGHT {
            AgcParams::tight()
        } else {
            AgcParams::stock()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn natural_is_p3_a3() {
        let c = Config::natural();
        assert!(c.enable_beamforming);
        assert!(!c.enable_postfilter);
        assert!(c.enable_apm);
        assert_eq!(c.ns_level, 0);
        assert_eq!(c.agc_profile, AGC_PROFILE_TIGHT);
        assert!(!c.enable_voice_enhance);
    }

    #[test]
    fn communication_profile() {
        let mut c = Config::natural();
        c.apply_profile(PROFILE_COMMUNICATION);
        assert!(c.enable_postfilter);
        assert_eq!(c.ns_level, -1);
    }

    #[test]
    fn natural_profile_and_default() {
        let mut c = Config::default();
        c.apply_profile(PROFILE_NATURAL);
        assert!(!c.enable_postfilter);
        assert_eq!(c.ns_level, NS_LEVEL_DEFAULT);
    }

    #[test]
    fn resolve_clamps_invalid_values() {
        let mut c = Config::natural();
        c.ns_level = 99;
        assert_eq!(c.resolve_ns_level(), NS_LEVEL_DEFAULT);
        c.ns_level = -2;
        assert_eq!(c.resolve_ns_level(), NS_LEVEL_DEFAULT);
        c.ve_gain_floor = 0.0;
        assert_eq!(c.resolve_ve_gain_floor(), VE_GAIN_FLOOR_DEFAULT);
        c.ve_gain_floor = 1.5;
        assert_eq!(c.resolve_ve_gain_floor(), VE_GAIN_FLOOR_DEFAULT);
        c.agc_profile = 9;
        assert_eq!(c.resolve_agc_profile(), AGC_PROFILE_TIGHT);
        c.agc_profile = AGC_PROFILE_STOCK;
        assert_eq!(c.agc_params(), AgcParams::stock());
        c.agc_profile = AGC_PROFILE_TIGHT;
        assert_eq!(c.agc_params(), AgcParams::tight());
    }
}
