//! Dockable Fitness-for-Service (FFS) crack-front profile & API 579 FAD panels,
//! hosted in `panel_runtime` (`ffs` and `fad`) and accompanied by a
//! 3D viewport crack-front overlay (`overlay`) with station click-to-focus.
//!
//! All fracture computations and unit conversions run through `results.ffs` and read-only
//! `fieldcraft_engine::ffs` helpers; nothing here calls `model.resolve()` or touches `fieldcraft-warp3d`.

use std::collections::BTreeMap;
use std::sync::Arc;

use egui::{Align2, Color32, FontId, Pos2, Rect, RichText, Stroke, pos2, vec2};
use fieldcraft_engine::ffs::{
    EvaluatedStep, FadOption, FadPoint, FadSummary, FfsMaterialDefaults, FfsReport, KrSource, LimitingMode, MatPointStatus, MatReport,
    ReactionComponent, RingSample, SecondaryMode, SecondaryScaling, SpreadStatus, StationProfile, StepStationPoint, StressState, TempSource,
    Ucs66Curve,
};
use fieldcraft_engine::results::Quantity;
use fieldcraft_model::DisplaySystem;
use serde_json::{Map, Value, json};

use crate::ModelApp;
use crate::ffs_charts::PinnedFadSnapshot;
use crate::results::{Plot, count, number, with_unit};
use crate::theme::Tokens;

const PLOT_HEIGHT: f32 = 148.0;
const FAD_HEIGHT: f32 = 168.0;
const MAT_CHART_MIN_HEIGHT: f32 = 220.0;
const FAD_MAX_HEIGHT: f32 = 360.0;
pub(crate) const AXIS_LEFT: f32 = 54.0;
pub(crate) const AXIS_BOTTOM: f32 = 20.0;
pub(crate) const AXIS_TOP: f32 = 8.0;
pub(crate) const AXIS_RIGHT: f32 = 10.0;
const FAD_WIDE_SPLIT_MIN_WIDTH: f32 = 540.0;
const HIT_RADIUS_PX: f32 = 12.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ProfileQuantity {
    #[default]
    J,
    Ki,
    Kii,
    Kiii,
    KjPlaneStrain,
    KjPlaneStress,
    T11,
    T33,
}

impl ProfileQuantity {
    const ALL: [Self; 8] = [Self::J, Self::Ki, Self::Kii, Self::Kiii, Self::KjPlaneStrain, Self::KjPlaneStress, Self::T11, Self::T33];

    fn label(self) -> &'static str {
        match self {
            Self::J => "J-integral",
            Self::Ki => "K_I (interaction)",
            Self::Kii => "K_II (interaction)",
            Self::Kiii => "K_III (interaction)",
            Self::KjPlaneStrain => "K_J (plane strain)",
            Self::KjPlaneStress => "K_J (plane stress)",
            Self::T11 => "T_11 stress",
            Self::T33 => "T_33 stress",
        }
    }

    fn value(self, p: &StationProfile) -> Option<f64> {
        match self {
            Self::J => Some(p.j_mean),
            Self::Ki => p.k_i_mean,
            Self::Kii => p.k_ii_mean,
            Self::Kiii => p.k_iii_mean,
            Self::KjPlaneStrain => p.k_j_plane_strain,
            Self::KjPlaneStress => p.k_j_plane_stress,
            Self::T11 => p.t_11_mean,
            Self::T33 => p.t_33_mean,
        }
    }

    fn history_value(self, pt: &StepStationPoint) -> Option<f64> {
        match self {
            Self::J => Some(pt.j_mean),
            Self::Ki => pt.k_i_mean,
            Self::Kii => pt.k_ii_mean,
            Self::Kiii => pt.k_iii_mean,
            Self::KjPlaneStrain => pt.k_j_plane_strain,
            Self::KjPlaneStress => pt.k_j_plane_stress,
            Self::T11 => pt.t_11_mean,
            Self::T33 => pt.t_33_mean,
        }
    }

    fn unit(self, units: &DisplaySystem, k_unit: &str) -> String {
        match self {
            Self::J => units.symbol(Quantity::ForcePerLength).to_string(),
            Self::Ki | Self::Kii | Self::Kiii | Self::KjPlaneStrain | Self::KjPlaneStress => k_unit.to_string(),
            Self::T11 | Self::T33 => units.symbol(Quantity::Pressure).to_string(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FfsChartTab {
    #[default]
    FrontProfile,
    RingConvergence,
    LoadHistory,
}

impl FfsChartTab {
    const ALL: [Self; 3] = [Self::FrontProfile, Self::RingConvergence, Self::LoadHistory];

    fn as_str(self) -> &'static str {
        match self {
            Self::FrontProfile => "front_profile",
            Self::RingConvergence => "ring_convergence",
            Self::LoadHistory => "load_history",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::FrontProfile => "Front Profile",
            Self::RingConvergence => "Ring Convergence",
            Self::LoadHistory => "Load History",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FrontAxis {
    #[default]
    PhysicalS,
    NormalizedSNorm,
}

impl FrontAxis {
    fn label(self) -> &'static str {
        match self {
            Self::PhysicalS => "s (arc length)",
            Self::NormalizedSNorm => "s / L (normalised)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RingExclusionChoice {
    #[default]
    Auto,
    Count(u8),
}

impl RingExclusionChoice {
    const ALL: [Self; 6] = [Self::Auto, Self::Count(0), Self::Count(1), Self::Count(2), Self::Count(3), Self::Count(4)];

    fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Count(0) => "0",
            Self::Count(1) => "1",
            Self::Count(2) => "2",
            Self::Count(3) => "3",
            _ => "4",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (drop inner if ≥ 3)",
            Self::Count(0) => "0 (keep all rings)",
            Self::Count(1) => "1 inner ring",
            Self::Count(2) => "2 inner rings",
            Self::Count(3) => "3 inner rings",
            _ => "4 inner rings",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Option2SourceChoice {
    #[default]
    ModelMaterial,
    RambergOsgood,
}

impl Option2SourceChoice {
    fn as_str(self) -> &'static str {
        match self {
            Self::ModelMaterial => "model_material",
            Self::RambergOsgood => "ramberg_osgood",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::ModelMaterial => "Model material",
            Self::RambergOsgood => "Ramberg–Osgood",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LrModeChoice {
    #[default]
    ReferenceStress,
    DirectLoadRatio,
    ReactionRatio,
}

impl LrModeChoice {
    fn as_str(self) -> &'static str {
        match self {
            Self::ReferenceStress => "reference_stress",
            Self::DirectLoadRatio => "direct_load_ratio",
            Self::ReactionRatio => "reaction_ratio",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::ReferenceStress => "Reference stress",
            Self::DirectLoadRatio => "Direct L_r",
            Self::ReactionRatio => "BC reaction ratio",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FadPanelTab {
    #[default]
    Fad,
    MatMpt,
}

impl FadPanelTab {
    const ALL: [Self; 2] = [Self::Fad, Self::MatMpt];

    fn label(self) -> &'static str {
        match self {
            Self::Fad => "FAD",
            Self::MatMpt => "MAT / MPT",
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Fad => "fad",
            Self::MatMpt => "mat_mpt",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ToughnessModeChoice {
    #[default]
    KMat,
    JIc,
    AsmeExemption,
    CvnOptionB,
    CvnOptionC,
    MasterCurve,
}

impl ToughnessModeChoice {
    const ALL: [Self; 6] = [Self::KMat, Self::JIc, Self::AsmeExemption, Self::CvnOptionB, Self::CvnOptionC, Self::MasterCurve];

    fn as_str(self) -> &'static str {
        match self {
            Self::KMat => "k_mat",
            Self::JIc => "j_ic",
            Self::AsmeExemption => "asme_exemption",
            Self::CvnOptionB => "cvn_option_b",
            Self::CvnOptionC => "cvn_option_c",
            Self::MasterCurve => "master_curve",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::KMat => "K_mat",
            Self::JIc => "J_Ic",
            Self::AsmeExemption => "ASME UCS-66",
            Self::CvnOptionB => "CVN Option B",
            Self::CvnOptionC => "CVN Option C",
            Self::MasterCurve => "Master Curve",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum StationModeChoice {
    #[default]
    Governing,
    SelectedStation,
    Annex9I,
}

impl StationModeChoice {
    fn label(self) -> &'static str {
        match self {
            Self::Governing => "Governing (worst station)",
            Self::SelectedStation => "Selected station",
            Self::Annex9I => "Annex 9I (front-averaged K_I)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum UpperShelfCapChoice {
    #[default]
    None,
    Fixed,
    WallinJ1mm,
}

impl UpperShelfCapChoice {
    fn label(self) -> &'static str {
        match self {
            Self::None => "Default (220 MPa√m on 9F)",
            Self::Fixed => "Fixed K_max",
            Self::WallinJ1mm => "Wallin J_1mm (Option A)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ConstraintChoice {
    #[default]
    None,
    Api579Annex9H,
}

impl ConstraintChoice {
    fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Api579Annex9H => "API 579 Annex 9H (T-stress)",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FfsCacheKey {
    step: String,
    revision: u64,
    results_stored: u64,
    active_frame: Option<usize>,
    units_label: String,
    params_fingerprint: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MatCacheKey {
    step: String,
    revision: u64,
    results_stored: u64,
    active_frame: Option<usize>,
    units_label: String,
    params_fingerprint: String,
}

#[derive(Clone, Debug, Default)]
struct FfsTextBuffers {
    units_label: String,
    sigma_ref_full: String,
    l_r_full: String,
    limit_load: String,
    k_mat: String,
    j_ic: String,
    ramberg_alpha: String,
    ramberg_n: String,
    elastic_load_scale: String,
    sigma_ys: String,
    sigma_uts: String,
    l_r_max: String,
    young: String,
    poisson: String,
    assessment_temp: String,
    cvn: String,
    test_temp: String,
    cvn_sigma_ys: String,
    specimen_width: String,
    t_28j: String,
    cv_us: String,
    t_0: String,
    toughness_prob: String,
    b_eff: String,
    k_max: String,
    wallin_use_energy: String,
    delta_t0_min: String,
    psf_p: String,
    psf_sr: String,
    psf_k: String,
    k_i_sr: String,
    sigma_ref_sr: String,
    t_11_sr: String,
    flaw_size: String,
    mat_t_min: String,
    mat_t_max: String,
    mat_ref_pressure: String,
}

/// Session-only state for the FFS crack-front profile & API 579 FAD panel.
/// Physical inputs are stored in SI so switching display units preserves exact values.
#[derive(Clone, Debug)]
pub struct FfsState {
    pub chart_tab: FfsChartTab,
    pub quantity: ProfileQuantity,
    pub x_axis: FrontAxis,
    pub ring_exclusion: RingExclusionChoice,
    pub show_ring_band: bool,
    pub selected_domain: Option<String>,
    pub hovered_domain: Option<String>,

    pub fad_enabled: bool,
    pub fad_option: FadOption,
    pub option2_source: Option2SourceChoice,
    pub ramberg_alpha: Option<f64>,
    pub ramberg_n: Option<f64>,
    pub elastic_step: Option<String>,
    pub elastic_load_scale: Option<f64>,
    pub lr_mode: LrModeChoice,
    pub sigma_ref_full_si: Option<f64>,
    pub l_r_full: Option<f64>,
    pub bc_set: String,
    pub reaction_component: ReactionComponent,
    pub limit_load_si: Option<f64>,
    pub toughness_mode: ToughnessModeChoice,
    pub k_mat_si: Option<f64>,
    pub j_ic_si: Option<f64>,
    pub j_ic_plane_strain: bool,
    pub kr_source: KrSource,
    pub station_mode: StationModeChoice,
    pub sigma_ys_si: Option<f64>,
    pub sigma_uts_si: Option<f64>,
    pub l_r_max: Option<f64>,
    pub young_si: Option<f64>,
    pub poisson: Option<f64>,

    pub ucs_curve: Ucs66Curve,
    pub low_sulfur: bool,
    pub temp_source: TempSource,
    pub assessment_temp_si: Option<f64>,
    pub cvn_j: Option<f64>,
    pub test_temp_si: Option<f64>,
    pub cvn_sigma_ys_si: Option<f64>,
    pub specimen_width_si: Option<f64>,
    pub t_28j_si: Option<f64>,
    pub cv_us_j: Option<f64>,
    pub t_0_si: Option<f64>,
    pub toughness_prob: Option<f64>,
    pub b_eff_si: Option<f64>,
    pub mixed_mode: bool,
    pub upper_shelf_cap: UpperShelfCapChoice,
    pub k_max_si: Option<f64>,
    pub wallin_use_energy_j: Option<f64>,
    pub wallin_lower_bound_5pct: bool,
    pub constraint: ConstraintChoice,
    pub delta_t0_min_si: Option<f64>,
    pub method_a_enabled: bool,
    pub psf_p: Option<f64>,
    pub psf_sr: Option<f64>,
    pub psf_k: Option<f64>,
    pub secondary_enabled: bool,
    pub sec_mode: SecondaryMode,
    pub sec_scaling: SecondaryScaling,
    pub k_i_sr_si: Option<f64>,
    pub sigma_ref_sr_si: Option<f64>,
    pub t_11_sr_si: Option<f64>,
    pub flaw_size_si: Option<f64>,
    pub sec_plane_strain: bool,

    pub fad_tab: FadPanelTab,
    pub mat_t_min_si: Option<f64>,
    pub mat_t_max_si: Option<f64>,
    pub mat_n_points: usize,
    pub mat_ref_pressure_si: Option<f64>,

    buffers: FfsTextBuffers,
    cache_key: Option<FfsCacheKey>,
    evaluated_cache_key: Option<FfsCacheKey>,
    pub cached_report: Option<Arc<FfsReport>>,
    pub last_error: Option<String>,
    mat_cache_key: Option<MatCacheKey>,
    evaluated_mat_cache_key: Option<MatCacheKey>,
    pub cached_mat_report: Option<Arc<MatReport>>,
    pub mat_last_error: Option<String>,
    pub(crate) pinned_fad: Option<PinnedFadSnapshot>,
    fad_copied_until: Option<f64>,
    /// Tracks `Session::opened()` for the dismissible post-reload `FfsState` notice banner.
    pub reload_notice_opened: Option<u64>,
    pub reload_notice_dismissed: bool,
}

impl Default for FfsState {
    fn default() -> Self {
        Self {
            chart_tab: FfsChartTab::default(),
            quantity: ProfileQuantity::default(),
            x_axis: FrontAxis::default(),
            ring_exclusion: RingExclusionChoice::default(),
            show_ring_band: true,
            selected_domain: None,
            hovered_domain: None,
            fad_enabled: false,
            fad_option: FadOption::Option1,
            option2_source: Option2SourceChoice::ModelMaterial,
            ramberg_alpha: Some(1.0),
            ramberg_n: Some(5.0),
            elastic_step: None,
            elastic_load_scale: None,
            lr_mode: LrModeChoice::ReferenceStress,
            sigma_ref_full_si: None,
            l_r_full: None,
            bc_set: String::new(),
            reaction_component: ReactionComponent::Magnitude,
            limit_load_si: None,
            toughness_mode: ToughnessModeChoice::KMat,
            k_mat_si: None,
            j_ic_si: None,
            j_ic_plane_strain: true,
            kr_source: KrSource::Auto,
            station_mode: StationModeChoice::Governing,
            sigma_ys_si: None,
            sigma_uts_si: None,
            l_r_max: None,
            young_si: None,
            poisson: None,
            ucs_curve: Ucs66Curve::B,
            low_sulfur: false,
            temp_source: TempSource::Scalar,
            assessment_temp_si: Some(293.15),
            cvn_j: None,
            test_temp_si: Some(273.15), // unit-factors: default UI seed temperature (0 °C in K)
            cvn_sigma_ys_si: None,
            specimen_width_si: None,
            t_28j_si: None,
            cv_us_j: None,
            t_0_si: None,
            toughness_prob: None,
            b_eff_si: None,
            mixed_mode: false,
            upper_shelf_cap: UpperShelfCapChoice::None,
            k_max_si: Some(220.0e6),
            wallin_use_energy_j: None,
            wallin_lower_bound_5pct: true,
            constraint: ConstraintChoice::None,
            delta_t0_min_si: None,
            method_a_enabled: false,
            psf_p: Some(1.0),
            psf_sr: Some(1.0),
            psf_k: Some(1.0),
            secondary_enabled: false,
            sec_mode: SecondaryMode::Additive,
            sec_scaling: SecondaryScaling::Constant,
            k_i_sr_si: None,
            sigma_ref_sr_si: None,
            t_11_sr_si: None,
            flaw_size_si: None,
            sec_plane_strain: true,
            fad_tab: FadPanelTab::Fad,
            mat_t_min_si: Some(173.15),
            mat_t_max_si: Some(373.15),
            mat_n_points: 25,
            mat_ref_pressure_si: None,
            buffers: FfsTextBuffers::default(),
            cache_key: None,
            evaluated_cache_key: None,
            cached_report: None,
            last_error: None,
            mat_cache_key: None,
            evaluated_mat_cache_key: None,
            cached_mat_report: None,
            mat_last_error: None,
            pinned_fad: None,
            fad_copied_until: None,
            reload_notice_opened: None,
            reload_notice_dismissed: false,
        }
    }
}

impl FfsState {
    /// Return the cached FFS report if it matches `step`.
    pub fn report_for(&self, step: &str) -> Option<&Arc<FfsReport>> {
        self.cached_report.as_ref().filter(|r| r.step == step)
    }

    /// Return the cached MAT/MPT report if it matches `step`.
    pub fn mat_report_for(&self, step: &str) -> Option<&Arc<MatReport>> {
        self.cached_mat_report.as_ref().filter(|r| r.step == step)
    }

    /// Track document reloads strictly via `Session::opened()` (ignoring `0`).
    pub fn sync_reload_notice(&mut self, opened: u64) {
        if opened == 0 {
            return;
        }
        if self.reload_notice_opened != Some(opened) {
            self.reload_notice_opened = Some(opened);
            self.reload_notice_dismissed = false;
            self.pinned_fad = None;
        }
    }

    /// Invalidate the cached `results.ffs` and `results.ffs.mat` evaluations so the next frame re-evaluates.
    pub fn invalidate(&mut self) {
        self.cache_key = None;
        self.evaluated_cache_key = None;
        self.mat_cache_key = None;
        self.evaluated_mat_cache_key = None;
    }

    fn is_fad_stale(&self) -> bool {
        self.cached_report.is_some() && self.evaluated_cache_key != self.cache_key
    }

    fn is_mat_stale(&self) -> bool {
        self.cached_mat_report.is_some() && self.evaluated_mat_cache_key != self.mat_cache_key
    }

    fn has_invalid_override_buffers(&self) -> bool {
        let mut bad = validate_buf(&self.buffers.b_eff, NumRule::Positive).is_some()
            || validate_buf(&self.buffers.toughness_prob, NumRule::UnitOpen).is_some()
            || validate_buf(&self.buffers.sigma_ys, NumRule::Positive).is_some()
            || validate_buf(&self.buffers.sigma_uts, NumRule::Positive).is_some()
            || validate_buf(&self.buffers.l_r_max, NumRule::Positive).is_some()
            || validate_buf(&self.buffers.young, NumRule::Positive).is_some()
            || validate_buf(&self.buffers.poisson, NumRule::Poisson).is_some();
        match self.upper_shelf_cap {
            UpperShelfCapChoice::None => {}
            UpperShelfCapChoice::Fixed => bad |= validate_buf(&self.buffers.k_max, NumRule::Positive).is_some(),
            UpperShelfCapChoice::WallinJ1mm => bad |= validate_buf(&self.buffers.wallin_use_energy, NumRule::Positive).is_some(),
        }
        if self.constraint == ConstraintChoice::Api579Annex9H {
            bad |= validate_buf(&self.buffers.delta_t0_min, NumRule::NonPositive).is_some();
        }
        bad
    }

    fn has_invalid_psf_buffers(&self) -> bool {
        self.method_a_enabled
            && (validate_buf(&self.buffers.psf_p, NumRule::Positive).is_some()
                || validate_buf(&self.buffers.psf_sr, NumRule::Positive).is_some()
                || validate_buf(&self.buffers.psf_k, NumRule::Positive).is_some())
    }

    fn has_invalid_secondary_buffers(&self) -> bool {
        self.secondary_enabled
            && (validate_buf(&self.buffers.k_i_sr, NumRule::AnyFinite).is_some()
                || validate_buf(&self.buffers.sigma_ref_sr, NumRule::NonNegative).is_some()
                || validate_buf(&self.buffers.t_11_sr, NumRule::AnyFinite).is_some()
                || validate_buf(&self.buffers.flaw_size, NumRule::Positive).is_some())
    }

    fn has_invalid_fad_buffers(&self) -> bool {
        let mut bad = self.has_invalid_override_buffers() || self.has_invalid_psf_buffers() || self.has_invalid_secondary_buffers();
        if self.fad_option == FadOption::Option2 && self.option2_source == Option2SourceChoice::RambergOsgood {
            bad |= validate_buf(&self.buffers.ramberg_alpha, NumRule::Positive).is_some()
                || validate_buf(&self.buffers.ramberg_n, NumRule::Positive).is_some();
        }
        if self.fad_option == FadOption::Option3 && self.elastic_step.is_some() {
            bad |= validate_buf(&self.buffers.elastic_load_scale, NumRule::Positive).is_some();
        }
        bad |= match self.lr_mode {
            LrModeChoice::ReferenceStress => validate_buf(&self.buffers.sigma_ref_full, NumRule::Positive).is_some(),
            LrModeChoice::DirectLoadRatio => validate_buf(&self.buffers.l_r_full, NumRule::Positive).is_some(),
            LrModeChoice::ReactionRatio => validate_buf(&self.buffers.limit_load, NumRule::Positive).is_some(),
        };
        bad |= match self.toughness_mode {
            ToughnessModeChoice::KMat => validate_buf(&self.buffers.k_mat, NumRule::Positive).is_some(),
            ToughnessModeChoice::JIc => validate_buf(&self.buffers.j_ic, NumRule::Positive).is_some(),
            ToughnessModeChoice::AsmeExemption => validate_buf(&self.buffers.assessment_temp, NumRule::AnyFinite).is_some(),
            ToughnessModeChoice::CvnOptionB => {
                validate_buf(&self.buffers.cvn, NumRule::Positive).is_some()
                    || validate_buf(&self.buffers.test_temp, NumRule::AnyFinite).is_some()
                    || validate_buf(&self.buffers.assessment_temp, NumRule::AnyFinite).is_some()
                    || validate_buf(&self.buffers.specimen_width, NumRule::Positive).is_some()
                    || validate_buf(&self.buffers.cvn_sigma_ys, NumRule::Positive).is_some()
            }
            ToughnessModeChoice::CvnOptionC => {
                validate_buf(&self.buffers.t_28j, NumRule::AnyFinite).is_some()
                    || validate_buf(&self.buffers.cv_us, NumRule::Positive).is_some()
                    || validate_buf(&self.buffers.assessment_temp, NumRule::AnyFinite).is_some()
            }
            ToughnessModeChoice::MasterCurve => {
                validate_buf(&self.buffers.t_0, NumRule::AnyFinite).is_some()
                    || validate_buf(&self.buffers.assessment_temp, NumRule::AnyFinite).is_some()
            }
        };
        bad
    }

    fn has_invalid_mat_buffers(&self) -> bool {
        validate_buf(&self.buffers.mat_t_min, NumRule::AnyFinite).is_some()
            || validate_buf(&self.buffers.mat_t_max, NumRule::AnyFinite).is_some()
            || mat_temp_range_error(&self.buffers, self.mat_t_min_si, self.mat_t_max_si).is_some()
            || self.mat_n_points < 2
            || validate_buf(&self.buffers.mat_ref_pressure, NumRule::Positive).is_some()
    }

    /// Summary JSON exposed through `ui.inspect["ffs"]`.
    pub fn inspect_json(&self, open: bool, fad_open: bool) -> Value {
        let verdict = self.cached_report.as_ref().and_then(|r| r.fad.as_ref()).and_then(|f| f.active_verdict.as_ref());
        let mat_status_counts = self.cached_mat_report.as_ref().map(|r| {
            let (mut converged, mut limit_load, mut sec_zero, mut dnc) = (0usize, 0usize, 0usize, 0usize);
            for pt in &r.points {
                match pt.status {
                    MatPointStatus::Converged => converged += 1,
                    MatPointStatus::LimitLoadGoverned => limit_load += 1,
                    MatPointStatus::SecondaryFractureAtZeroLoad => sec_zero += 1,
                    MatPointStatus::DidNotConverge => dnc += 1,
                }
            }
            json!({
                "converged": converged,
                "limit_load_governed": limit_load,
                "secondary_fracture_at_zero_load": sec_zero,
                "did_not_converge": dnc,
            })
        });
        json!({
            "open": open,
            "fad_open": fad_open,
            "chart_tab": self.chart_tab.as_str(),
            "step": self.cached_report.as_ref().map(|r| r.step.as_str()),
            "selected_domain": self.selected_domain,
            "active_frame": self.cached_report.as_ref().and_then(|r| r.active_frame),
            "acceptable": verdict.map(|v| v.acceptable),
            "reserve_factor": verdict.and_then(|v| v.reserve_factor),
            "stations": self.cached_report.as_ref().map(|r| r.active_profiles.len()),
            "worst_spread_status": self.cached_report.as_ref().map(|r| r.worst_spread_status),
            "fad_tab": self.fad_tab.as_str(),
            "units_label": (!self.buffers.units_label.is_empty()).then_some(self.buffers.units_label.as_str()),
            "mat": self.cached_mat_report.as_ref().and_then(|r| r.mat_k),
            "mat_status_counts": mat_status_counts,
            "last_error": self.last_error.as_deref(),
            "mat_last_error": self.mat_last_error.as_deref(),
        })
    }

    fn sync_buffers(&mut self, units: &DisplaySystem) {
        let label = units.label();
        if self.buffers.units_label == label {
            return;
        }
        self.buffers.units_label = label;
        self.cached_mat_report = None;
        self.mat_cache_key = None;
        self.mat_last_error = None;
        let fmt_opt = |v: Option<f64>| v.filter(|x| x.is_finite()).map_or_else(String::new, format_input_number);
        let fmt_qty = |q: Quantity, v: Option<f64>| fmt_opt(v.and_then(|si| units.express(q, si).ok()));
        let (k_scale, _) = k_scale_and_unit(units);
        let fmt_k = |v: Option<f64>| fmt_opt(v.map(|si| si * k_scale));

        self.buffers.sigma_ref_full = fmt_qty(Quantity::Pressure, self.sigma_ref_full_si);
        self.buffers.l_r_full = fmt_opt(self.l_r_full);
        self.buffers.limit_load = fmt_qty(Quantity::Force, self.limit_load_si);
        self.buffers.k_mat = fmt_k(self.k_mat_si);
        self.buffers.j_ic = fmt_qty(Quantity::ForcePerLength, self.j_ic_si);
        self.buffers.ramberg_alpha = fmt_opt(self.ramberg_alpha);
        self.buffers.ramberg_n = fmt_opt(self.ramberg_n);
        self.buffers.elastic_load_scale = fmt_opt(self.elastic_load_scale);
        self.buffers.sigma_ys = fmt_qty(Quantity::Pressure, self.sigma_ys_si);
        self.buffers.sigma_uts = fmt_qty(Quantity::Pressure, self.sigma_uts_si);
        self.buffers.l_r_max = fmt_opt(self.l_r_max);
        self.buffers.young = fmt_qty(Quantity::Pressure, self.young_si);
        self.buffers.poisson = fmt_opt(self.poisson);
        self.buffers.assessment_temp = fmt_qty(Quantity::Temperature, self.assessment_temp_si);
        self.buffers.cvn = fmt_opt(self.cvn_j);
        self.buffers.test_temp = fmt_qty(Quantity::Temperature, self.test_temp_si);
        self.buffers.cvn_sigma_ys = fmt_qty(Quantity::Pressure, self.cvn_sigma_ys_si);
        self.buffers.specimen_width = fmt_qty(Quantity::Length, self.specimen_width_si);
        self.buffers.t_28j = fmt_qty(Quantity::Temperature, self.t_28j_si);
        self.buffers.cv_us = fmt_opt(self.cv_us_j);
        self.buffers.t_0 = fmt_qty(Quantity::Temperature, self.t_0_si);
        self.buffers.toughness_prob = fmt_opt(self.toughness_prob);
        self.buffers.b_eff = fmt_qty(Quantity::Length, self.b_eff_si);
        self.buffers.k_max = fmt_k(self.k_max_si);
        self.buffers.wallin_use_energy = fmt_opt(self.wallin_use_energy_j);
        self.buffers.delta_t0_min = fmt_qty(Quantity::TemperatureDifference, self.delta_t0_min_si);
        self.buffers.psf_p = fmt_opt(self.psf_p);
        self.buffers.psf_sr = fmt_opt(self.psf_sr);
        self.buffers.psf_k = fmt_opt(self.psf_k);
        self.buffers.k_i_sr = fmt_k(self.k_i_sr_si);
        self.buffers.sigma_ref_sr = fmt_qty(Quantity::Pressure, self.sigma_ref_sr_si);
        self.buffers.t_11_sr = fmt_qty(Quantity::Pressure, self.t_11_sr_si);
        self.buffers.flaw_size = fmt_qty(Quantity::Length, self.flaw_size_si);
        self.buffers.mat_t_min = fmt_qty(Quantity::Temperature, self.mat_t_min_si);
        self.buffers.mat_t_max = fmt_qty(Quantity::Temperature, self.mat_t_max_si);
        self.buffers.mat_ref_pressure = fmt_qty(Quantity::Pressure, self.mat_ref_pressure_si);
    }

    /// Build `results.ffs` JSON parameters in `units`. Returns `(params, fad_incomplete)`.
    pub fn build_params(&self, step: &str, active_frame: Option<usize>, units: &DisplaySystem, include_fad_if_ready: bool) -> (Value, bool) {
        let mut root = Map::new();
        root.insert("step".into(), json!(step));
        if let Some(frame) = active_frame {
            root.insert("frame".into(), json!(frame));
        }
        root.insert("exclude_inner_rings".into(), json!(self.ring_exclusion.as_str()));

        if !self.fad_enabled || !include_fad_if_ready {
            if let Some(dom) = self.selected_domain.as_deref().filter(|s| !s.is_empty()) {
                root.insert("domain_id".into(), json!(dom));
            }
            return (Value::Object(root), false);
        }

        let (k_scale, _) = k_scale_and_unit(units);
        let express_opt = |q: Quantity, si: Option<f64>| -> Option<f64> { si.and_then(|v| units.express(q, v).ok()).filter(|v| v.is_finite()) };

        let mut incomplete = false;
        let mut fad = Map::new();
        fad.insert(
            "option".into(),
            json!(match self.fad_option {
                FadOption::Option1 => "option1",
                FadOption::Option2 => "option2",
                FadOption::Option3 => "option3",
                _ => "option1",
            }),
        );
        fad.insert("option2_source".into(), json!(self.option2_source.as_str()));
        if self.fad_option == FadOption::Option2 && self.option2_source == Option2SourceChoice::RambergOsgood {
            match (self.ramberg_alpha, self.ramberg_n) {
                (Some(a), Some(n)) => {
                    fad.insert("ramberg_alpha".into(), json!(a));
                    fad.insert("ramberg_n".into(), json!(n));
                }
                _ => incomplete = true,
            }
        }
        if self.fad_option == FadOption::Option3
            && let Some(es) = self.elastic_step.as_deref().map(str::trim).filter(|s| !s.is_empty())
        {
            fad.insert("elastic_step".into(), json!(es));
            if let Some(scale) = self.elastic_load_scale.filter(|x| x.is_finite()) {
                fad.insert("elastic_load_scale".into(), json!(scale));
            }
        }

        fad.insert("lr_mode".into(), json!(self.lr_mode.as_str()));
        match self.lr_mode {
            LrModeChoice::ReferenceStress => match express_opt(Quantity::Pressure, self.sigma_ref_full_si) {
                Some(v) => {
                    fad.insert("sigma_ref_full".into(), json!(v));
                }
                None => incomplete = true,
            },
            LrModeChoice::DirectLoadRatio => match self.l_r_full.filter(|x| x.is_finite()) {
                Some(v) => {
                    fad.insert("l_r_full".into(), json!(v));
                }
                None => incomplete = true,
            },
            LrModeChoice::ReactionRatio => {
                let bc = self.bc_set.trim();
                let lim = express_opt(Quantity::Force, self.limit_load_si);
                if bc.is_empty() || lim.is_none() {
                    incomplete = true;
                } else if let Some(lim) = lim {
                    fad.insert("bc_set".into(), json!(bc));
                    fad.insert("reaction_component".into(), json!(reaction_component_str(self.reaction_component)));
                    fad.insert("limit_load".into(), json!(lim));
                }
            }
        }

        fad.insert(
            "temp_source".into(),
            json!(match self.temp_source {
                TempSource::Scalar => "scalar",
                TempSource::StationField => "station_field",
            }),
        );
        fad.insert("toughness_mode".into(), json!(self.toughness_mode.as_str()));
        match self.toughness_mode {
            ToughnessModeChoice::KMat => match self.k_mat_si.map(|v| v * k_scale).filter(|v| v.is_finite()) {
                Some(v) => {
                    fad.insert("k_mat".into(), json!(v));
                }
                None => incomplete = true,
            },
            ToughnessModeChoice::JIc => match express_opt(Quantity::ForcePerLength, self.j_ic_si) {
                Some(v) => {
                    fad.insert("j_ic".into(), json!(v));
                    fad.insert("j_ic_plane_strain".into(), json!(self.j_ic_plane_strain));
                }
                None => incomplete = true,
            },
            ToughnessModeChoice::AsmeExemption => {
                fad.insert(
                    "ucs_curve".into(),
                    json!(match self.ucs_curve {
                        Ucs66Curve::A => "a",
                        Ucs66Curve::B => "b",
                        Ucs66Curve::C => "c",
                        Ucs66Curve::D => "d",
                    }),
                );
                fad.insert("low_sulfur".into(), json!(self.low_sulfur));
                if self.temp_source == TempSource::Scalar {
                    match express_opt(Quantity::Temperature, self.assessment_temp_si) {
                        Some(v) => {
                            fad.insert("assessment_temp".into(), json!(v));
                        }
                        None => incomplete = true,
                    }
                }
            }
            ToughnessModeChoice::CvnOptionB => {
                match self.cvn_j.filter(|x| x.is_finite()) {
                    Some(v) => {
                        fad.insert("cvn".into(), json!(v));
                    }
                    None => incomplete = true,
                }
                match express_opt(Quantity::Temperature, self.test_temp_si) {
                    Some(v) => {
                        fad.insert("test_temp".into(), json!(v));
                    }
                    None => incomplete = true,
                }
                if self.temp_source == TempSource::Scalar {
                    match express_opt(Quantity::Temperature, self.assessment_temp_si) {
                        Some(v) => {
                            fad.insert("assessment_temp".into(), json!(v));
                        }
                        None => incomplete = true,
                    }
                }
                if let Some(v) = express_opt(Quantity::Pressure, self.cvn_sigma_ys_si) {
                    fad.insert("cvn_sigma_ys".into(), json!(v));
                }
                if let Some(v) = express_opt(Quantity::Length, self.specimen_width_si) {
                    fad.insert("specimen_width".into(), json!(v));
                }
            }
            ToughnessModeChoice::CvnOptionC => {
                match express_opt(Quantity::Temperature, self.t_28j_si) {
                    Some(v) => {
                        fad.insert("t_28j".into(), json!(v));
                    }
                    None => incomplete = true,
                }
                if self.temp_source == TempSource::Scalar {
                    match express_opt(Quantity::Temperature, self.assessment_temp_si) {
                        Some(v) => {
                            fad.insert("assessment_temp".into(), json!(v));
                        }
                        None => incomplete = true,
                    }
                }
                if let Some(v) = self.cv_us_j.filter(|x| x.is_finite()) {
                    fad.insert("cv_us".into(), json!(v));
                }
            }
            ToughnessModeChoice::MasterCurve => {
                match express_opt(Quantity::Temperature, self.t_0_si) {
                    Some(v) => {
                        fad.insert("t_0".into(), json!(v));
                    }
                    None => incomplete = true,
                }
                if self.temp_source == TempSource::Scalar {
                    match express_opt(Quantity::Temperature, self.assessment_temp_si) {
                        Some(v) => {
                            fad.insert("assessment_temp".into(), json!(v));
                        }
                        None => incomplete = true,
                    }
                }
            }
        }
        if let Some(p) = self.toughness_prob.filter(|x| x.is_finite()) {
            fad.insert("toughness_prob".into(), json!(p));
        }
        if let Some(b) = express_opt(Quantity::Length, self.b_eff_si) {
            fad.insert("b_eff".into(), json!(b));
        }

        let kr_src_effective = if self.fad_option == FadOption::Option3 {
            KrSource::ElasticJe
        } else if self.kr_source == KrSource::ElasticJe {
            KrSource::Auto
        } else {
            self.kr_source
        };
        fad.insert("kr_source".into(), json!(kr_source_str(kr_src_effective)));
        match self.station_mode {
            StationModeChoice::Governing => {
                fad.insert("station_mode".into(), json!("governing"));
            }
            StationModeChoice::SelectedStation => {
                if let Some(dom) = self.selected_domain.as_deref().filter(|s| !s.is_empty()) {
                    fad.insert("station_mode".into(), json!("domain_id"));
                    fad.insert("domain_id".into(), json!(dom));
                } else {
                    fad.insert("station_mode".into(), json!("governing"));
                }
            }
            StationModeChoice::Annex9I => {
                fad.insert("station_mode".into(), json!("annex9i"));
            }
        }
        if self.mixed_mode {
            fad.insert("mixed_mode".into(), json!(true));
        }
        match self.upper_shelf_cap {
            UpperShelfCapChoice::None => {}
            UpperShelfCapChoice::Fixed => {
                if let Some(v) = self.k_max_si.map(|x| x * k_scale).filter(|x| x.is_finite()) {
                    fad.insert("upper_shelf_cap".into(), json!({"type": "fixed", "k_max": v}));
                } else {
                    incomplete = true;
                }
            }
            UpperShelfCapChoice::WallinJ1mm => {
                if let Some(u) = self.wallin_use_energy_j.filter(|x| x.is_finite()) {
                    fad.insert(
                        "upper_shelf_cap".into(),
                        json!({"type": "wallin_j1mm", "use_energy": u, "lower_bound_5pct": self.wallin_lower_bound_5pct}),
                    );
                } else {
                    incomplete = true;
                }
            }
        }
        match self.constraint {
            ConstraintChoice::None => {}
            ConstraintChoice::Api579Annex9H => {
                let mut c = Map::new();
                c.insert("type".into(), json!("api579_annex9h"));
                if let Some(dt) = express_opt(Quantity::TemperatureDifference, self.delta_t0_min_si) {
                    c.insert("delta_t0_min".into(), json!(dt));
                }
                fad.insert("constraint".into(), Value::Object(c));
            }
        }
        if self.method_a_enabled {
            let mut m = Map::new();
            if let Some(v) = self.psf_p.filter(|x| x.is_finite()) {
                m.insert("psf_p".into(), json!(v));
            }
            if let Some(v) = self.psf_sr.filter(|x| x.is_finite()) {
                m.insert("psf_sr".into(), json!(v));
            }
            if let Some(v) = self.psf_k.filter(|x| x.is_finite()) {
                m.insert("psf_k".into(), json!(v));
            }
            fad.insert("method_a_psf".into(), Value::Object(m));
        }
        if self.secondary_enabled {
            let k_sr = self.k_i_sr_si.map(|x| x * k_scale).filter(|x| x.is_finite());
            let s_sr = express_opt(Quantity::Pressure, self.sigma_ref_sr_si);
            if let (Some(k_sr), Some(s_sr)) = (k_sr, s_sr) {
                let mut sec = Map::new();
                sec.insert(
                    "mode".into(),
                    json!(match self.sec_mode {
                        SecondaryMode::Additive => "additive",
                        SecondaryMode::Partitioned => "partitioned",
                    }),
                );
                sec.insert(
                    "scaling".into(),
                    json!(match self.sec_scaling {
                        SecondaryScaling::Constant => "constant",
                        SecondaryScaling::ProportionalToLoadFactor => "proportional_to_load_factor",
                    }),
                );
                sec.insert("k_i_sr".into(), json!(k_sr));
                sec.insert("sigma_ref_sr".into(), json!(s_sr));
                if let Some(t11) = express_opt(Quantity::Pressure, self.t_11_sr_si) {
                    sec.insert("t_11_sr".into(), json!(t11));
                }
                if let Some(a) = express_opt(Quantity::Length, self.flaw_size_si) {
                    sec.insert("flaw_size".into(), json!(a));
                }
                sec.insert("plane_strain".into(), json!(self.sec_plane_strain));
                fad.insert("secondary_override".into(), Value::Object(sec));
            } else {
                incomplete = true;
            }
        }

        if let Some(v) = express_opt(Quantity::Pressure, self.sigma_ys_si) {
            fad.insert("sigma_ys".into(), json!(v));
        }
        if let Some(v) = express_opt(Quantity::Pressure, self.sigma_uts_si) {
            fad.insert("sigma_uts".into(), json!(v));
        }
        if let Some(v) = self.l_r_max.filter(|x| x.is_finite()) {
            fad.insert("l_r_max".into(), json!(v));
        }
        if let Some(v) = express_opt(Quantity::Pressure, self.young_si) {
            fad.insert("young".into(), json!(v));
        }
        if let Some(v) = self.poisson.filter(|x| x.is_finite()) {
            fad.insert("poisson".into(), json!(v));
        }

        if !incomplete {
            root.insert("fad".into(), Value::Object(fad));
        }
        let fad_handles_domain =
            !incomplete && self.station_mode == StationModeChoice::SelectedStation && self.selected_domain.as_deref().is_some_and(|s| !s.is_empty());
        if !fad_handles_domain && let Some(dom) = self.selected_domain.as_deref().filter(|s| !s.is_empty()) {
            root.insert("domain_id".into(), json!(dom));
        }
        (Value::Object(root), incomplete)
    }

    /// Build `results.ffs.mat` JSON parameters in `units`. Returns `(params, mat_incomplete)`.
    pub fn build_mat_params(&self, step: &str, active_frame: Option<usize>, units: &DisplaySystem) -> (Value, bool) {
        let (mut base, fad_incomplete) = self.build_params(step, active_frame, units, true);
        let express_opt = |q: Quantity, si: Option<f64>| -> Option<f64> { si.and_then(|v| units.express(q, v).ok()).filter(|v| v.is_finite()) };
        let mut sweep = Map::new();
        let mut mat_incomplete = fad_incomplete || base.get("fad").is_none();
        match express_opt(Quantity::Temperature, self.mat_t_min_si) {
            Some(v) => {
                sweep.insert("t_min".into(), json!(v));
            }
            None => mat_incomplete = true,
        }
        match express_opt(Quantity::Temperature, self.mat_t_max_si) {
            Some(v) => {
                sweep.insert("t_max".into(), json!(v));
            }
            None => mat_incomplete = true,
        }
        sweep.insert("n_points".into(), json!(self.mat_n_points.clamp(2, 100)));
        if let Some(p_ref) = express_opt(Quantity::Pressure, self.mat_ref_pressure_si) {
            sweep.insert("ref_pressure".into(), json!(p_ref));
        }
        if let Value::Object(ref mut obj) = base {
            obj.insert("mat_sweep".into(), Value::Object(sweep));
        }
        (base, mat_incomplete)
    }
}

impl ModelApp {
    fn ensure_fracture_plot(&mut self) {
        if self.session.results_view.is_none() {
            if let Some(step) = self.session.current_fracture_steps().first().map(|s| (*s).to_string()) {
                let _ = self.run("results.deformed", json!({"step": step}));
            } else {
                let _ = self.run("results.deformed", json!({}));
            }
        }
    }

    pub(crate) fn sync_ffs_panel_visibility(&mut self) {
        let has_results = crate::results::shown(&self.session).is_some();
        let show_ffs = self.ui.show_ffs;
        let show_fad = self.ui.show_fad;
        self.with_panels(|_, panels| {
            if has_results || !show_ffs {
                let _ = panels.set_panel_visible(crate::panels::PANEL_FFS, show_ffs);
            }
            if has_results || !show_fad {
                let _ = panels.set_panel_visible(crate::panels::PANEL_FAD, show_fad);
            }
        });
    }

    /// Toggle the dockable FFS crack-front assessment panel from the ribbon or results controls.
    pub(crate) fn open_ffs(&mut self) {
        if self.ui.show_ffs {
            self.ui.show_ffs = false;
            self.sync_ffs_panel_visibility();
            return;
        }
        self.ensure_fracture_plot();
        self.ui.show_ffs = true;
        self.ffs.get_or_insert_with(FfsState::default);
        self.sync_ffs_panel_visibility();
        self.follow_stage("results.ffs");
    }

    /// Toggle the dockable API 579 FAD curve panel from results controls or FFS controls.
    pub(crate) fn open_fad(&mut self) {
        if self.ui.show_fad {
            self.ui.show_fad = false;
            if let Some(ffs) = &mut self.ffs {
                ffs.fad_enabled = false;
            }
            self.sync_ffs_panel_visibility();
            return;
        }
        self.ensure_fracture_plot();
        self.ui.show_fad = true;
        self.ffs.get_or_insert_with(FfsState::default).fad_enabled = true;
        self.sync_ffs_panel_visibility();
        self.follow_stage("results.ffs");
    }
}

pub(crate) fn k_scale_and_unit(units: &DisplaySystem) -> (f64, String) {
    fieldcraft_engine::units::stress_sqrt_length_scale(fieldcraft_engine::units::si(), units)
}

/// Thresholds for formatting plain decimals vs scientific notation in numeric inputs.
const INPUT_PLAIN_RANGE: std::ops::Range<f64> = 1e-3..1e6; // unit-factors: formatting range, not a unit conversion

fn format_input_number(v: f64) -> String {
    if !v.is_finite() {
        return String::new();
    }
    let abs = v.abs();
    if abs == 0.0 {
        "0".to_string()
    } else if INPUT_PLAIN_RANGE.contains(&abs) {
        let s = format!("{v:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        format!("{v:.4e}")
    }
}

fn parse_input_f64(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    trimmed.replace(',', "").parse::<f64>().ok().filter(|x| x.is_finite())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumRule {
    AnyFinite,
    Positive,
    NonNegative,
    NonPositive,
    UnitOpen,
    Poisson,
}

fn validate_buf(raw: &str, rule: NumRule) -> Option<&'static str> {
    if raw.trim().is_empty() {
        return None;
    }
    let Some(v) = parse_input_f64(raw) else {
        return Some("Enter a finite number");
    };
    match rule {
        NumRule::AnyFinite => None,
        NumRule::Positive if v > 0.0 => None,
        NumRule::Positive => Some("Must be > 0"),
        NumRule::NonNegative if v >= 0.0 => None,
        NumRule::NonNegative => Some("Must be ≥ 0"),
        NumRule::NonPositive if v <= 0.0 => None,
        NumRule::NonPositive => Some("Must be ≤ 0"),
        NumRule::UnitOpen if v > 0.0 && v < 1.0 => None,
        NumRule::UnitOpen => Some("Must be in (0, 1)"),
        NumRule::Poisson if v > -1.0 && v < 0.5 => None,
        NumRule::Poisson => Some("Must be in (−1, 0.5)"),
    }
}

fn mat_temp_range_error(buffers: &FfsTextBuffers, t_min_si: Option<f64>, t_max_si: Option<f64>) -> Option<&'static str> {
    let (lo, hi) = match (parse_input_f64(&buffers.mat_t_min), parse_input_f64(&buffers.mat_t_max)) {
        (Some(lo), Some(hi)) => (lo, hi),
        _ => (t_min_si?, t_max_si?),
    };
    (lo >= hi).then_some("T_min must be < T_max")
}

fn help_icon(ui: &mut egui::Ui, tip: &str, t: &Tokens) {
    ui.label(RichText::new("?").small().color(t.text_dim)).on_hover_text(tip);
}

fn label_with_help(ui: &mut egui::Ui, label: impl Into<String>, tip: &str, t: &Tokens) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label.into()).small().color(t.text_dim));
        help_icon(ui, tip, t);
    });
}

fn draw_workflow_help_popover(ui: &mut egui::Ui, t: &Tokens) {
    ui.menu_button(RichText::new("?").small().color(t.text_dim), |ui| {
        ui.set_min_width(240.0);
        ui.label(RichText::new("API 579-1 Part 9 workflow").small().strong());
        ui.add_space(2.0);
        ui.label(RichText::new("1. Profiles — inspect K_I, J, T_11 & ring convergence").small().color(t.text_dim));
        ui.label(RichText::new("2. FAD assessment — compare (L_r, K_r) against Options 1–3").small().color(t.text_dim));
        ui.label(RichText::new("3. Annex 9J MAT/MPT — sweep temperature for minimum allowable T").small().color(t.text_dim));
    });
}

fn reaction_component_str(c: ReactionComponent) -> &'static str {
    match c {
        ReactionComponent::X => "x",
        ReactionComponent::Y => "y",
        ReactionComponent::Z => "z",
        ReactionComponent::Magnitude => "magnitude",
    }
}

fn reaction_component_label(c: ReactionComponent) -> &'static str {
    match c {
        ReactionComponent::Magnitude => "Magnitude |R|",
        ReactionComponent::X => "|R_x|",
        ReactionComponent::Y => "|R_y|",
        ReactionComponent::Z => "|R_z|",
    }
}

fn kr_source_str(k: KrSource) -> &'static str {
    match k {
        KrSource::Auto => "auto",
        KrSource::ElasticKi => "elastic_ki",
        KrSource::LinearScaledStep1Ki => "linear_scaled_step1_ki",
        KrSource::KjPlaneStrain => "kj_plane_strain",
        KrSource::KjPlaneStress => "kj_plane_stress",
        KrSource::ElasticJe => "elastic_je",
    }
}

fn kr_source_label(k: KrSource) -> &'static str {
    match k {
        KrSource::Auto => "Auto (elastic K_I preferred)",
        KrSource::ElasticKi => "Elastic K_I",
        KrSource::LinearScaledStep1Ki => "Scaled Step-1 K_I",
        KrSource::KjPlaneStrain => "K_J (plane strain)",
        KrSource::KjPlaneStress => "K_J (plane stress)",
        KrSource::ElasticJe => "Elastic J_e (Option 3)",
    }
}

fn spread_color(status: SpreadStatus, t: &Tokens) -> Color32 {
    match status {
        SpreadStatus::Good => t.ok,
        SpreadStatus::Caution => t.warm,
        SpreadStatus::Poor => t.error,
        SpreadStatus::Unverified => t.text_dim,
    }
}

fn spread_label(status: SpreadStatus) -> &'static str {
    match status {
        SpreadStatus::Good => "Good",
        SpreadStatus::Caution => "Caution",
        SpreadStatus::Poor => "Poor",
        SpreadStatus::Unverified => "Unverified",
    }
}

fn limiting_mode_label(mode: LimitingMode) -> &'static str {
    match mode {
        LimitingMode::Unloaded => "Unloaded",
        LimitingMode::Fracture => "Fracture",
        LimitingMode::ElasticPlastic => "Elastic–plastic",
        LimitingMode::PlasticCollapse => "Plastic collapse",
    }
}

fn stress_state_label(s: StressState) -> &'static str {
    match s {
        StressState::PlaneStrain => "Plane strain",
        StressState::PlaneStress => "Plane stress",
    }
}

const LOCAL_AXIS_LEGEND: &str = "(x1=advance, x2=normal, x3=tangent)";

fn check_fracture_ready(app: &ModelApp, plot: &Plot, ui: &mut egui::Ui, t: &Tokens) -> bool {
    let has_fracture = app.session.fracture_history(&plot.view.step).is_some_and(|h| h.has_domains());
    let has_current_result = app.session.result(&plot.view.step).is_some();
    if !has_current_result || !has_fracture {
        let msg = if !has_current_result {
            format!("Fracture results for step `{}` are stale or cleared; solve or import results again.", plot.view.step)
        } else {
            format!("Step `{}` has no crack-front fracture results. Select a fracture step or solve with crack_front.", plot.view.step)
        };
        ui.label(RichText::new(msg).small().color(t.text_dim));
        ui.add_space(4.0);
        ui.label(RichText::new("To run FFS / FAD:").small().strong().color(t.text));
        ui.label(RichText::new("1. Define crack_front set").small().color(t.text_dim));
        ui.label(RichText::new("2. Solve Static or NonlinearStatic with crack_front").small().color(t.text_dim));
        ui.label(RichText::new("3. Open FFS / FAD to evaluate").small().color(t.text_dim));
        return false;
    }
    true
}

fn prepare_and_evaluate(
    app: &mut ModelApp,
    plot: &Plot,
    state: &mut FfsState,
    require_fad: bool,
) -> (Option<FfsMaterialDefaults>, Vec<String>, Vec<String>, Value, bool) {
    state.sync_buffers(&plot.units);
    if require_fad || app.ui.show_fad {
        state.fad_enabled = true;
    }

    if let Some(sel) = state.selected_domain.as_deref()
        && !app.session.fracture_history(&plot.view.step).is_some_and(|h| h.iter_domains().any(|d| d.domain_id == sel))
    {
        state.selected_domain = None;
    }

    let ffs_ctx = fieldcraft_engine::ffs::context(&app.session, &plot.view.step);
    let defaults = ffs_ctx.defaults;
    let bc_sets = ffs_ctx.bc_sets;
    let elastic_steps = ffs_ctx.elastic_steps;
    if let Some(es) = state.elastic_step.as_deref()
        && !elastic_steps.iter().any(|s| s == es)
    {
        state.elastic_step = None;
    }
    if state.bc_set.is_empty()
        && let Some(first) = bc_sets.first()
    {
        state.bc_set = first.clone();
    }

    let active_frame = plot.frame().map(|(k, ..)| k);
    let (params, fad_incomplete) = state.build_params(&plot.view.step, active_frame, &plot.units, true);
    let desired_key = FfsCacheKey {
        step: plot.view.step.clone(),
        revision: app.session.revision(),
        results_stored: app.session.results_stored(),
        active_frame,
        units_label: plot.units.label(),
        params_fingerprint: params.to_string(),
    };

    if state.cache_key.as_ref() != Some(&desired_key) {
        // Store the attempted key immediately so invalid user inputs never loop at 60 FPS.
        state.cache_key = Some(desired_key);
        if state.has_invalid_fad_buffers() {
            state.last_error = None;
        } else {
            match app.run("results.ffs", params.clone()) {
                Ok(val) => match serde_json::from_value::<FfsReport>(val) {
                    Ok(report) => {
                        if !report.active_profiles.is_empty()
                            && state.selected_domain.as_ref().is_none_or(|sel| !report.active_profiles.iter().any(|p| p.domain_id == *sel))
                        {
                            state.selected_domain = report.active_profiles.first().map(|p| p.domain_id.clone());
                        }
                        state.cached_report = Some(Arc::new(report));
                        state.evaluated_cache_key = state.cache_key.clone();
                        state.last_error = None;
                    }
                    Err(e) => {
                        state.last_error = Some(format!("Failed to decode FFS report: {e}"));
                    }
                },
                Err(err) => {
                    state.last_error = Some(err);
                    if state.cached_report.as_ref().is_some_and(|r| r.step != plot.view.step) {
                        state.cached_report = None;
                    }
                }
            }
        }
    }

    let session_export_params = app.session.params_with_units("results.ffs", &params);
    (defaults, bc_sets, elastic_steps, session_export_params, fad_incomplete)
}

fn prepare_and_evaluate_mat(app: &mut ModelApp, plot: &Plot, state: &mut FfsState) -> (Value, bool) {
    state.sync_buffers(&plot.units);
    let is_nonlinear =
        app.session.model.step(&plot.view.step).is_some_and(|s| matches!(s.procedure, fieldcraft_model::Procedure::NonlinearStatic { .. }));
    let active_frame = if is_nonlinear { None } else { plot.frame().map(|(k, ..)| k) };
    let (params, mat_incomplete) = state.build_mat_params(&plot.view.step, active_frame, &plot.units);
    let desired_key = MatCacheKey {
        step: plot.view.step.clone(),
        revision: app.session.revision(),
        results_stored: app.session.results_stored(),
        active_frame,
        units_label: plot.units.label(),
        params_fingerprint: params.to_string(),
    };
    if state.mat_cache_key.as_ref() != Some(&desired_key) {
        // Store attempted key immediately so invalid inputs never loop at 60 FPS.
        state.mat_cache_key = Some(desired_key);
        if !mat_incomplete && !state.has_invalid_mat_buffers() {
            match app.run("results.ffs.mat", params.clone()) {
                Ok(val) => match serde_json::from_value::<MatReport>(val) {
                    Ok(report) => {
                        state.cached_mat_report = Some(Arc::new(report));
                        state.evaluated_mat_cache_key = state.mat_cache_key.clone();
                        state.mat_last_error = None;
                    }
                    Err(e) => {
                        state.cached_mat_report = None;
                        state.mat_last_error = Some(format!("Failed to decode MAT/MPT report: {e}"));
                    }
                },
                Err(err) => {
                    state.cached_mat_report = None;
                    state.mat_last_error = Some(err);
                }
            }
        } else {
            state.mat_last_error = None;
        }
    }
    let session_export_params = app.session.params_with_units("results.ffs.mat", &params);
    (session_export_params, mat_incomplete)
}

fn measured_label_width(ui: &egui::Ui, sample: &str) -> f32 {
    let font_id = egui::TextStyle::Small.resolve(ui.style());
    ui.painter().layout_no_wrap(sample.to_string(), font_id, Color32::WHITE).size().x.ceil() + 2.0
}

fn draw_frame_status_bar(ui: &mut egui::Ui, report: &FfsReport, t: &Tokens, sync_frame: &mut Option<usize>) {
    let eval_frames: Vec<&EvaluatedStep> = report.evaluated_steps.iter().filter(|e| e.frame_index.is_some()).collect();
    let row_h = ui.spacing().interact_size.y;
    egui::Frame::NONE.fill(t.field).stroke(Stroke::new(1.0, t.border)).corner_radius(3.0).inner_margin(egui::Margin::symmetric(8, 4)).show(
        ui,
        |ui| {
            ui.set_min_width(ui.available_width());
            ui.set_min_height(row_h);
            ui.set_max_height(row_h);
            if report.active_profiles.is_empty() && !eval_frames.is_empty() {
                let cur_frame = report.active_frame.unwrap_or(0);
                let nearest = eval_frames.iter().copied().min_by(|a, b| {
                    let da = a.frame_index.unwrap_or(0).abs_diff(cur_frame);
                    let db = b.frame_index.unwrap_or(0).abs_diff(cur_frame);
                    da.cmp(&db).then_with(|| b.frame_index.unwrap_or(0).cmp(&a.frame_index.unwrap_or(0)))
                });
                let prev_eval = eval_frames.iter().rev().copied().find(|e| e.frame_index.is_some_and(|f| f < cur_frame));
                let next_eval = eval_frames.iter().copied().find(|e| e.frame_index.is_some_and(|f| f > cur_frame));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if let Some(n) = nearest
                        && let Some(fi) = n.frame_index
                        && ui.small_button(format!("Jump to Inc {} (λ = {})", n.increment, number(n.load_factor))).clicked()
                    {
                        *sync_frame = Some(fi);
                    }
                    if let Some(p) = prev_eval
                        && nearest.is_none_or(|n| n.frame_index != p.frame_index)
                        && let Some(fi) = p.frame_index
                        && ui.small_button(format!("◀ Inc {}", p.increment)).clicked()
                    {
                        *sync_frame = Some(fi);
                    }
                    if let Some(nx) = next_eval
                        && nearest.is_none_or(|n| n.frame_index != nx.frame_index)
                        && let Some(fi) = nx.frame_index
                        && ui.small_button(format!("Inc {} ▶", nx.increment)).clicked()
                    {
                        *sync_frame = Some(fi);
                    }
                    let frame_desc = report.active_frame.map_or_else(|| "this state".into(), |f| format!("frame {f}"));
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(format!("No fracture domains evaluated on {frame_desc} (λ = {}).", number(report.active_load_factor)))
                                    .small()
                                    .color(t.warm),
                            )
                            .truncate(),
                        );
                    });
                });
            } else if report.active_profiles.is_empty() {
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.add(egui::Label::new(RichText::new("No evaluated fracture frames in this step.").small().color(t.text_dim)).truncate());
                });
            } else {
                let frame_part = match report.active_frame {
                    Some(f) => format!("Frame {f} (Inc {})", report.active_warp_step),
                    None => format!("Inc {}", report.active_warp_step),
                };
                let summary = format!("{frame_part} · λ = {} · {} stations", number(report.active_load_factor), report.active_profiles.len());
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.add(egui::Label::new(RichText::new(summary).small().monospace().color(t.text)).truncate());
                });
            }
        },
    );
    ui.add_space(4.0);
}

fn draw_reload_notice_banner(ui: &mut egui::Ui, state: &mut FfsState, opened: u64, t: &Tokens) {
    state.sync_reload_notice(opened);
    if opened == 0 || state.reload_notice_opened != Some(opened) || state.reload_notice_dismissed {
        return;
    }
    egui::Frame::NONE.fill(t.field).stroke(Stroke::new(1.0, t.border)).corner_radius(3.0).inner_margin(egui::Margin::symmetric(8, 4)).show(
        ui,
        |ui| {
            ui.horizontal(|ui| {
                ui.add(
                    egui::Label::new(RichText::new("FFS/FAD panel options reset to defaults when a file is opened.").small().color(t.text_dim))
                        .wrap(),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Dismiss").clicked() {
                        state.reload_notice_dismissed = true;
                    }
                });
            });
        },
    );
    ui.add_space(4.0);
}

fn draw_wave_b_diagnostics(ui: &mut egui::Ui, app: &ModelApp, plot: &Plot, selected_domain: Option<&str>, t: &Tokens) {
    let Some(history) = app.session.fracture_history(&plot.view.step) else { return };
    let has_split_rings = history.frames.iter().any(|f| f.stations.iter().any(|s| s.split_rings.as_ref().is_some_and(|r| !r.is_empty())));
    if history.step0.is_none() && history.split_provenance.is_none() && !has_split_rings {
        return;
    }

    let step0 = history.step0.as_ref().and_then(|s| serde_json::to_value(s).ok()).and_then(|v| serde_json::from_value(v).ok());
    let split_provenance = history.split_provenance.as_ref().and_then(|p| serde_json::to_value(p).ok()).and_then(|v| serde_json::from_value(v).ok());
    let split_station = if has_split_rings {
        let active_frame = plot.frame().map(|(k, ..)| k);
        let frame = active_frame
            .and_then(|idx| {
                history
                    .frames
                    .iter()
                    .find(|f| f.frame_index == idx && f.stations.iter().any(|s| s.split_rings.as_ref().is_some_and(|r| !r.is_empty())))
            })
            .or_else(|| history.frames.iter().rev().find(|f| f.stations.iter().any(|s| s.split_rings.as_ref().is_some_and(|r| !r.is_empty()))));
        frame.and_then(|f| {
            let station = selected_domain
                .and_then(|dom| f.stations.iter().find(|s| s.domain_id == dom && s.split_rings.as_ref().is_some_and(|r| !r.is_empty())))
                .or_else(|| f.stations.iter().find(|s| s.split_rings.as_ref().is_some_and(|r| !r.is_empty())))?;
            let rings = station.split_rings.as_ref().and_then(|r| serde_json::to_value(r).ok()).and_then(|v| serde_json::from_value(v).ok())?;
            Some((f.frame_index, station.domain_id.clone(), rings))
        })
    } else {
        None
    };

    let snap = crate::ffs_diagnostics::DiagnosticsSnapshot { step0, split_provenance, split_station };
    crate::ffs_diagnostics::draw(ui, &snap, &plot.units, t);
}

fn fad_option_label(opt: FadOption) -> &'static str {
    match opt {
        FadOption::Option1 => "Option 1",
        FadOption::Option2 => "Option 2",
        FadOption::Option3 => "Option 3",
        _ => "Other",
    }
}

fn format_fad_summary(
    step: &str,
    report: &FfsReport,
    v: &FadPoint,
    fad_option: FadOption,
    units: &DisplaySystem,
    mat_report: Option<&MatReport>,
) -> String {
    let verdict = if v.acceptable { "ACCEPTABLE" } else { "UNACCEPTABLE" };
    let rf = v.reserve_factor.map_or_else(|| "—".to_string(), number);
    let margin = v.safety_margin.map_or_else(|| "—".to_string(), number);
    let frame_str = report.active_frame.map_or_else(|| format!("step {}", report.active_warp_step), |f| format!("frame {f}"));
    let mut parts = vec![
        format!("API 579 FAD · Step {step} ({frame_str}) · {}", fad_option_label(fad_option)),
        format!("Verdict: {verdict} · RF = {rf} (margin {margin}) · Station {}", v.domain_id),
        format!("L_r = {} · K_r = {} (allow {}) · {}", number(v.l_r), number(v.k_r), number(v.k_r_allow), limiting_mode_label(v.limiting_mode)),
        format!("Units: {}", units.label()),
    ];
    if let Some(mat_k) = mat_report.and_then(|m| m.mat_k)
        && let Ok(mat_disp) = units.express(Quantity::Temperature, mat_k)
        && mat_disp.is_finite()
    {
        parts.push(format!("MAT = {}", with_unit(number(mat_disp), Some(units.symbol(Quantity::Temperature)))));
    }
    parts.join("\n")
}

fn draw_stale_inputs_badge(ui: &mut egui::Ui, stale: bool, t: &Tokens) {
    if !stale {
        return;
    }
    ui.label(RichText::new("⚠ Inputs changed — re-evaluate").small().color(t.warm));
    ui.add_space(4.0);
}

fn draw_fad_verdict_header(
    ui: &mut egui::Ui,
    state: &mut FfsState,
    report: &FfsReport,
    units: &DisplaySystem,
    mat_report: Option<&MatReport>,
    t: &Tokens,
) {
    let row_h = ui.spacing().interact_size.y;
    let now = ui.ctx().input(|i| i.time);
    let copied = state.fad_copied_until.is_some_and(|until| now < until);
    let active_verdict = report.fad.as_ref().and_then(|f| f.active_verdict.as_ref());

    egui::Frame::NONE.fill(t.field).stroke(Stroke::new(1.0, t.border)).corner_radius(3.0).inner_margin(egui::Margin::symmetric(8, 4)).show(
        ui,
        |ui| {
            ui.allocate_ui_with_layout(vec2(ui.available_width(), row_h), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                if let Some(v) = active_verdict {
                    let (badge, color) = if v.acceptable { ("✔ ACCEPTABLE", t.ok) } else { ("⚠ UNACCEPTABLE", t.error) };
                    let rf = v.reserve_factor.map_or_else(|| "—".to_string(), number);
                    let margin = v.safety_margin.map_or_else(|| "—".to_string(), number);
                    ui.label(RichText::new(badge).strong().color(color));
                    ui.label(
                        RichText::new(format!("RF = {rf} (margin {margin}) · {} · L_r = {} · K_r = {}", v.domain_id, number(v.l_r), number(v.k_r)))
                            .small()
                            .monospace()
                            .color(t.text),
                    );
                } else {
                    ui.label(RichText::new("No active FAD verdict for this frame").small().color(t.text_dim));
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let copy_label = if copied { "Copied" } else { "Copy summary" };
                    if ui
                        .add_enabled(active_verdict.is_some(), egui::Button::new(copy_label).small())
                        .on_hover_text("Copy concise plain-text FAD verdict summary to clipboard")
                        .clicked()
                        && let Some(v) = active_verdict
                    {
                        let summary = format_fad_summary(&report.step, report, v, state.fad_option, units, mat_report);
                        ui.ctx().copy_text(summary);
                        state.fad_copied_until = Some(now + 2.0);
                    }

                    if state.pinned_fad.is_some() && ui.small_button("Clear pin").on_hover_text("Remove pinned ghost FAD curve").clicked() {
                        state.pinned_fad = None;
                    }

                    if let Some(fad) = report.fad.as_ref()
                        && ui.small_button("Pin").on_hover_text("Pin current FAD curve as a ghost overlay").clicked()
                    {
                        state.pinned_fad = Some(PinnedFadSnapshot {
                            label: format!("{} · {}", report.step, fad_option_label(state.fad_option)),
                            step: report.step.clone(),
                            trajectory: fad.trajectory.iter().map(|p| (p.l_r, p.k_r)).collect(),
                            active_point: fad.active_verdict.as_ref().map(|v| (v.l_r, v.k_r)),
                            reserve_factor: fad.active_verdict.as_ref().and_then(|v| v.reserve_factor),
                            acceptable: fad.active_verdict.as_ref().map(|v| v.acceptable),
                        });
                    }
                });
            });
        },
    );
    ui.add_space(4.0);
}

fn draw_diagnostics(ui: &mut egui::Ui, report: Option<&FfsReport>, last_error: Option<&str>, t: &Tokens) {
    if let Some(report) = report
        && !report.diagnostics.is_empty()
    {
        ui.add_space(4.0);
        for d in &report.diagnostics {
            let (prefix, color) = match d.severity {
                fieldcraft_engine::ffs::DiagnosticSeverity::Error => ("✖ ", t.error),
                fieldcraft_engine::ffs::DiagnosticSeverity::Warning => ("⚠ ", t.warm),
                fieldcraft_engine::ffs::DiagnosticSeverity::Info => ("ℹ ", t.text_dim),
            };
            ui.add(egui::Label::new(RichText::new(format!("{prefix}{}", d.message)).small().color(color)).wrap());
        }
    }
    if let Some(err) = last_error {
        ui.add_space(2.0);
        ui.add(egui::Label::new(RichText::new(err).small().color(t.error)).wrap());
    }
}

fn apply_post_actions(
    app: &mut ModelApp,
    plot: &Plot,
    clicked_station: Option<StationProfile>,
    sync_frame: Option<usize>,
    export_cmd: &str,
    export_params: Option<Value>,
) {
    if let Some(prof) = clicked_station {
        focus_station(app, plot, &prof);
    }
    if let Some(frame) = sync_frame {
        let _ = app.run("results.frame", json!({"step": plot.view.step, "frame": frame}));
    }
    if let Some(export) = export_params {
        app.export_csv_with(export_cmd, export);
    }
}

/// Dockable FFS crack-front profile, ring convergence, and load history panel body.
pub fn ffs_body(app: &mut ModelApp, ui: &mut egui::Ui, t: &Tokens) {
    let Some(plot) = app.plot() else { return };
    egui::ScrollArea::vertical().id_salt("fc_ffs_scroll").auto_shrink([false, false]).show(ui, |ui| {
        if !check_fracture_ready(app, &plot, ui, t) {
            return;
        }

        let mut state = app.ffs.take().unwrap_or_default();
        let (_, _, _, session_export_params, _) = prepare_and_evaluate(app, &plot, &mut state, false);

        let mut export_params: Option<Value> = None;
        let mut clicked_station: Option<StationProfile> = None;
        let mut sync_frame: Option<usize> = None;
        let mut toggled_fad: Option<bool> = None;
        let opened = app.session.opened();
        let report_snapshot = state.report_for(&plot.view.step).cloned();

        ui.push_id("fc_ffs_contents", |ui| {
            let ring_bounds: Option<(usize, usize)> = report_snapshot.as_ref().and_then(|rep| {
                let mut lo = usize::MAX;
                let mut hi = 0usize;
                let mut any = false;
                for p in &rep.active_profiles {
                    for r in &p.rings {
                        lo = lo.min(r.ring);
                        hi = hi.max(r.ring);
                        any = true;
                    }
                }
                any.then_some((lo, hi))
            });
            let has_ring_1 = ring_bounds.is_none_or(|(lo, _)| lo == 1);

            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(format!("Step {}", plot.view.step)).small().color(t.text_dim));

                ui.label(RichText::new("Quantity").small().color(t.text_dim));
                egui::ComboBox::from_id_salt("fc_ffs_qty").selected_text(state.quantity.label()).width(142.0).show_ui(ui, |ui| {
                    for q in ProfileQuantity::ALL {
                        ui.selectable_value(&mut state.quantity, q, q.label());
                    }
                });

                ui.label(RichText::new("X").small().color(t.text_dim));
                egui::ComboBox::from_id_salt("fc_ffs_axis").selected_text(state.x_axis.label()).width(126.0).show_ui(ui, |ui| {
                    ui.selectable_value(&mut state.x_axis, FrontAxis::PhysicalS, FrontAxis::PhysicalS.label());
                    ui.selectable_value(&mut state.x_axis, FrontAxis::NormalizedSNorm, FrontAxis::NormalizedSNorm.label());
                });

                let mut exclude_ring1 = state.ring_exclusion != RingExclusionChoice::Count(0);
                if ui
                    .add_enabled(has_ring_1, egui::Checkbox::new(&mut exclude_ring1, "Exclude Ring 1"))
                    .on_hover_text("Exclude innermost crack-tip rosette ring distortion when 3+ rings are present")
                    .on_disabled_hover_text("Ring 1 is not present in this solve (rings start past Ring 1); Exclude Ring 1 has no effect")
                    .changed()
                {
                    state.ring_exclusion = if exclude_ring1 { RingExclusionChoice::Auto } else { RingExclusionChoice::Count(0) };
                }
                let rings_min_w = measured_label_width(ui, "Rings 10–99");
                let row_h = ui.spacing().interact_size.y;
                if let Some((min_r, max_r)) = ring_bounds {
                    ui.add_sized(
                        vec2(rings_min_w, row_h),
                        egui::Label::new(RichText::new(format!("Rings {min_r}–{max_r}")).small().color(t.text_dim)),
                    );
                } else {
                    ui.add_sized(vec2(rings_min_w, row_h), egui::Label::new(RichText::new("—").small().color(t.text_dim)));
                }

                label_with_help(
                    ui,
                    "Rings",
                    "Exclude innermost rosette rings (Auto drops Ring 1 when 3+ rings are present) to avoid crack-tip mesh distortion",
                    t,
                );
                egui::ComboBox::from_id_salt("fc_ffs_rings").selected_text(state.ring_exclusion.label()).width(156.0).show_ui(ui, |ui| {
                    for choice in RingExclusionChoice::ALL {
                        ui.selectable_value(&mut state.ring_exclusion, choice, choice.label());
                    }
                });

                if state.quantity == ProfileQuantity::J {
                    ui.checkbox(&mut state.show_ring_band, "Ring band").on_hover_text("Shade J_min..J_max across kept outer rings");
                }

                let mut fad_open = app.ui.show_fad;
                if ui
                    .checkbox(&mut fad_open, "API 579 FAD")
                    .on_hover_text("Open or close the dockable API 579-1 / ASME FFS-1 FAD curve window")
                    .changed()
                {
                    state.fad_enabled = fad_open;
                    toggled_fad = Some(fad_open);
                }

                if ui.button("Export CSV…").on_hover_text("Write crack-front profiles and FAD trajectory to RFC 4180 CSV (results.ffs)").clicked() {
                    export_params = Some(session_export_params.clone());
                }
                draw_workflow_help_popover(ui, t);
            });

            ui.add_space(4.0);

            if let Some(report) = report_snapshot.as_deref() {
                draw_frame_status_bar(ui, report, t, &mut sync_frame);
                draw_reload_notice_banner(ui, &mut state, opened, t);
                draw_wave_b_diagnostics(ui, app, &plot, state.selected_domain.as_deref(), t);
                draw_left_chart_pane(ui, &mut state, report, &plot, t, &mut clicked_station, &mut sync_frame);
            } else {
                draw_reload_notice_banner(ui, &mut state, opened, t);
                draw_wave_b_diagnostics(ui, app, &plot, state.selected_domain.as_deref(), t);
            }

            draw_diagnostics(ui, report_snapshot.as_deref(), state.last_error.as_deref(), t);
        });

        app.ffs = Some(state);

        if let Some(open) = toggled_fad {
            app.ui.show_fad = open;
            app.sync_ffs_panel_visibility();
        }
        apply_post_actions(app, &plot, clicked_station, sync_frame, "results.ffs", export_params);
    });
}

/// Dockable API 579-1 Option 1 / 2 / 3 Failure Assessment Diagram (FAD) panel body.
pub fn fad_body(app: &mut ModelApp, ui: &mut egui::Ui, t: &Tokens) {
    let Some(plot) = app.plot() else { return };
    egui::ScrollArea::vertical().id_salt("fc_fad_scroll").auto_shrink([false, false]).show(ui, |ui| {
        if !check_fracture_ready(app, &plot, ui, t) {
            return;
        }

        let mut state = app.ffs.take().unwrap_or_default();
        let (defaults, bc_sets, elastic_steps, ffs_export_params, fad_incomplete) = prepare_and_evaluate(app, &plot, &mut state, true);
        let (mat_export_params, mat_incomplete) =
            if state.fad_tab == FadPanelTab::MatMpt { prepare_and_evaluate_mat(app, &plot, &mut state) } else { (Value::Null, false) };

        let mut export_params: Option<Value> = None;
        let mut clicked_station: Option<StationProfile> = None;
        let mut sync_frame: Option<usize> = None;
        let opened = app.session.opened();
        let report_snapshot = state.report_for(&plot.view.step).cloned();
        let mat_snapshot = state.mat_report_for(&plot.view.step).cloned();
        let active_tab = state.fad_tab;

        ui.push_id("fc_fad_contents", |ui| {
            ui.horizontal_wrapped(|ui| {
                for tab in FadPanelTab::ALL {
                    ui.selectable_value(&mut state.fad_tab, tab, tab.label());
                }
                ui.separator();
                ui.label(RichText::new(format!("Step {}", plot.view.step)).small().color(t.text_dim));
                let ss_min_w = measured_label_width(ui, "Plane strain");
                let row_h = ui.spacing().interact_size.y;
                if let Some(st) = report_snapshot.as_ref().and_then(|rep| rep.active_profiles.iter().find_map(|p| p.interaction_stress_state)) {
                    ui.add_sized(vec2(ss_min_w, row_h), egui::Label::new(RichText::new(stress_state_label(st)).small().color(t.text_dim)));
                } else {
                    ui.add_sized(vec2(ss_min_w, row_h), egui::Label::new(RichText::new("—").small().color(t.text_dim)));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    draw_workflow_help_popover(ui, t);
                    let tip = match active_tab {
                        FadPanelTab::Fad => "Write crack-front profiles and FAD trajectory to RFC 4180 CSV (results.ffs)",
                        FadPanelTab::MatMpt => "Write Annex 9J MAT/MPT sweep to RFC 4180 CSV (results.ffs.mat)",
                    };
                    if ui.button("Export CSV…").on_hover_text(tip).clicked() {
                        export_params = Some(match active_tab {
                            FadPanelTab::Fad => ffs_export_params.clone(),
                            FadPanelTab::MatMpt => mat_export_params.clone(),
                        });
                    }
                });
            });

            ui.add_space(4.0);

            if active_tab == FadPanelTab::MatMpt {
                draw_stale_inputs_badge(ui, state.is_mat_stale(), t);
                let wide = ui.available_width() >= FAD_WIDE_SPLIT_MIN_WIDTH;
                let avail = ui.available_height();
                let chart_height =
                    if wide && avail.is_finite() { (avail - 64.0).clamp(MAT_CHART_MIN_HEIGHT, FAD_MAX_HEIGHT) } else { MAT_CHART_MIN_HEIGHT };
                if wide {
                    ui.columns(2, |cols| {
                        if let Some((left, right)) = cols.split_first_mut() {
                            draw_mat_inputs(left, &mut state, &plot.units, t);
                            draw_fad_inputs(left, &mut state, defaults.as_ref(), &bc_sets, &elastic_steps, &plot.units, t);
                            if let Some(right) = right.first_mut() {
                                draw_mat_chart_pane(right, mat_snapshot.as_deref(), &plot.units, mat_incomplete, chart_height, t);
                            }
                        }
                    });
                } else {
                    draw_mat_inputs(ui, &mut state, &plot.units, t);
                    draw_fad_inputs(ui, &mut state, defaults.as_ref(), &bc_sets, &elastic_steps, &plot.units, t);
                    ui.separator();
                    draw_mat_chart_pane(ui, mat_snapshot.as_deref(), &plot.units, mat_incomplete, chart_height, t);
                }
                if let Some(mrep) = mat_snapshot.as_deref() {
                    for d in &mrep.diagnostics {
                        let (prefix, color) = match d.severity {
                            fieldcraft_engine::ffs::DiagnosticSeverity::Error => ("✖ ", t.error),
                            fieldcraft_engine::ffs::DiagnosticSeverity::Warning => ("⚠ ", t.warm),
                            fieldcraft_engine::ffs::DiagnosticSeverity::Info => ("ℹ ", t.text_dim),
                        };
                        ui.add(egui::Label::new(RichText::new(format!("{prefix}{}", d.message)).small().color(color)).wrap());
                    }
                }
                if let Some(err) = state.mat_last_error.as_deref() {
                    ui.add(egui::Label::new(RichText::new(err).small().color(t.error)).wrap());
                }
            } else {
                if let Some(report) = report_snapshot.as_deref() {
                    draw_frame_status_bar(ui, report, t, &mut sync_frame);
                    draw_reload_notice_banner(ui, &mut state, opened, t);
                    draw_stale_inputs_badge(ui, state.is_fad_stale(), t);
                    draw_fad_verdict_header(ui, &mut state, report, &plot.units, mat_snapshot.as_deref(), t);
                    draw_wave_b_diagnostics(ui, app, &plot, state.selected_domain.as_deref(), t);

                    let wide = ui.available_width() >= FAD_WIDE_SPLIT_MIN_WIDTH;
                    let chart_height = if wide {
                        let avail = ui.available_height();
                        if avail.is_finite() { (avail - 64.0).clamp(FAD_HEIGHT, FAD_MAX_HEIGHT) } else { FAD_HEIGHT }
                    } else {
                        FAD_HEIGHT
                    };

                    if wide {
                        ui.columns(2, |cols| {
                            if let Some((left, right)) = cols.split_first_mut() {
                                draw_fad_inputs(left, &mut state, defaults.as_ref(), &bc_sets, &elastic_steps, &plot.units, t);
                                if let Some(right) = right.first_mut() {
                                    draw_fad_chart_pane(
                                        right,
                                        &mut state,
                                        report,
                                        &plot.units,
                                        fad_incomplete,
                                        chart_height,
                                        t,
                                        &mut clicked_station,
                                        &mut sync_frame,
                                    );
                                }
                            }
                        });
                    } else {
                        draw_fad_inputs(ui, &mut state, defaults.as_ref(), &bc_sets, &elastic_steps, &plot.units, t);
                        ui.separator();
                        draw_fad_chart_pane(
                            ui,
                            &mut state,
                            report,
                            &plot.units,
                            fad_incomplete,
                            chart_height,
                            t,
                            &mut clicked_station,
                            &mut sync_frame,
                        );
                    }
                } else {
                    draw_reload_notice_banner(ui, &mut state, opened, t);
                    draw_stale_inputs_badge(ui, state.is_fad_stale(), t);
                    draw_wave_b_diagnostics(ui, app, &plot, state.selected_domain.as_deref(), t);
                    draw_fad_inputs(ui, &mut state, defaults.as_ref(), &bc_sets, &elastic_steps, &plot.units, t);
                }

                draw_diagnostics(ui, report_snapshot.as_deref(), state.last_error.as_deref(), t);
            }
        });

        let export_cmd = match active_tab {
            FadPanelTab::Fad => "results.ffs",
            FadPanelTab::MatMpt => "results.ffs.mat",
        };
        app.ffs = Some(state);
        apply_post_actions(app, &plot, clicked_station, sync_frame, export_cmd, export_params);
    });
}

fn draw_left_chart_pane(
    ui: &mut egui::Ui,
    state: &mut FfsState,
    report: &FfsReport,
    plot: &Plot,
    t: &Tokens,
    clicked_station: &mut Option<StationProfile>,
    sync_frame: &mut Option<usize>,
) {
    let stress_state = report.active_profiles.iter().find_map(|p| p.interaction_stress_state);
    let ss_min_w = measured_label_width(ui, "Plane strain");
    let row_h = ui.spacing().interact_size.y;
    ui.horizontal_wrapped(|ui| {
        for tab in FfsChartTab::ALL {
            ui.selectable_value(&mut state.chart_tab, tab, tab.label());
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if let Some(st) = stress_state {
                ui.add_sized(vec2(ss_min_w, row_h), egui::Label::new(RichText::new(stress_state_label(st)).small().color(t.text_dim)));
            } else {
                ui.add_sized(vec2(ss_min_w, row_h), egui::Label::new(RichText::new("—").small().color(t.text_dim)));
            }
        });
    });
    ui.add_space(2.0);

    match state.chart_tab {
        FfsChartTab::FrontProfile => draw_profile_section(ui, state, report, plot, t, clicked_station),
        FfsChartTab::RingConvergence => draw_ring_convergence_section(ui, state, report, plot, t),
        FfsChartTab::LoadHistory => draw_load_history_section(ui, state, report, plot, t, sync_frame),
    }
}

/// Center the camera on `prof.focus_node` (strictly via `plot.node_position` so hidden/deformed
/// meshes are honored) and probe it when viewing the final solved state.
pub(crate) fn focus_station(app: &mut ModelApp, plot: &Plot, prof: &StationProfile) {
    let Some(node) = prof.focus_node else { return };
    let Some(at) = plot.node_position(node).filter(|p| p.is_finite()) else { return };
    app.cam.target = at;
    let is_final = plot.frame().is_none_or(|(k, _, n)| k + 1 >= n);
    if is_final && !plot.stale {
        let _ = app.probe_node(node);
    }
}

fn draw_profile_section(
    ui: &mut egui::Ui,
    state: &mut FfsState,
    report: &FfsReport,
    plot: &Plot,
    t: &Tokens,
    clicked_station: &mut Option<StationProfile>,
) {
    let (_, k_unit) = k_scale_and_unit(&plot.units);
    let len_unit = plot.units.symbol(Quantity::Length);
    let y_unit = state.quantity.unit(&plot.units, &k_unit);

    let (x_label, use_s_length) = match state.x_axis {
        FrontAxis::PhysicalS if report.active_profiles.iter().all(|p| p.s_length.is_some_and(f64::is_finite)) => (format!("s [{len_unit}]"), true),
        _ => ("s / L".to_string(), false),
    };

    let spread_pct = report.max_ring_spread.filter(|v| v.is_finite()).map_or_else(|| "—".into(), |s| format!("{:.1}%", s * 100.0));
    ui.horizontal(|ui| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                RichText::new(format!("Spread: {} ({spread_pct})", spread_label(report.worst_spread_status)))
                    .small()
                    .monospace()
                    .color(spread_color(report.worst_spread_status, t)),
            );
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.add(egui::Label::new(RichText::new(format!("{} along crack front [{y_unit}]", state.quantity.label())).strong()).truncate());
            });
        });
    });

    let profiles = &report.active_profiles;
    let points: Vec<(usize, f64, f64)> = profiles
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            let x = if use_s_length { p.s_length? } else { p.s_norm };
            let y = state.quantity.value(p)?;
            (x.is_finite() && y.is_finite()).then_some((i, x, y))
        })
        .collect();

    if points.is_empty() {
        let msg = if profiles.is_empty() {
            "No fracture domains were evaluated on this frame; use the status bar above or switch to Load History.".to_string()
        } else {
            format!("{} is unavailable for this solve (enable interaction_integral or switch quantity)", state.quantity.label())
        };
        crate::ffs_charts::draw_empty_chart_box(ui, PLOT_HEIGHT + AXIS_BOTTOM, &msg, t);
        return;
    }

    let (outer, response) = ui.allocate_exact_size(vec2(ui.available_width().max(120.0), PLOT_HEIGHT + AXIS_BOTTOM), egui::Sense::click());
    let rect = Rect::from_min_max(outer.min + vec2(AXIS_LEFT, AXIS_TOP), outer.max - vec2(AXIS_RIGHT, AXIS_BOTTOM));
    let painter = ui.painter_at(outer);
    painter.rect_filled(rect, 3.0, t.field);
    painter.rect_stroke(rect, 3.0, Stroke::new(1.0, t.border), egui::StrokeKind::Inside);

    let (mut x0, mut x1) = points.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &(_, x, _)| (a.min(x), b.max(x)));
    if !(x0 < x1) {
        x0 -= 0.5;
        x1 += 0.5;
    }
    let (mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(i, _, y) in &points {
        y0 = y0.min(y);
        y1 = y1.max(y);
        if state.quantity == ProfileQuantity::J
            && state.show_ring_band
            && let Some(p) = profiles.get(i)
        {
            if p.j_min.is_finite() {
                y0 = y0.min(p.j_min);
            }
            if p.j_max.is_finite() {
                y1 = y1.max(p.j_max);
            }
        }
    }
    if !(y0 < y1) {
        let pad = y0.abs().max(1.0) * 0.1;
        y0 -= pad;
        y1 += pad;
    } else {
        let pad = (y1 - y0) * 0.08;
        y0 -= pad;
        y1 += pad;
    }

    let map = |x: f64, y: f64| -> Pos2 {
        let tx = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0) as f32;
        let ty = ((y - y0) / (y1 - y0)).clamp(0.0, 1.0) as f32;
        pos2(rect.left() + tx * rect.width(), rect.bottom() - ty * rect.height())
    };

    let small = FontId::proportional(10.0);
    painter.text(pos2(rect.left() - 4.0, rect.top()), Align2::RIGHT_TOP, number(y1), small.clone(), t.text_dim);
    painter.text(pos2(rect.left() - 4.0, rect.bottom()), Align2::RIGHT_BOTTOM, number(y0), small.clone(), t.text_dim);
    painter.text(pos2(rect.left(), rect.bottom() + 2.0), Align2::LEFT_TOP, number(x0), small.clone(), t.text_dim);
    painter.text(pos2(rect.right(), rect.bottom() + 2.0), Align2::RIGHT_TOP, format!("{}  {x_label}", number(x1)), small, t.text_dim);

    if y0 < 0.0 && y1 > 0.0 {
        let y_zero = map(x0, 0.0).y;
        painter.line_segment([pos2(rect.left(), y_zero), pos2(rect.right(), y_zero)], Stroke::new(1.0, t.border));
    }

    // Ring min..max shaded band for J-integral.
    if state.quantity == ProfileQuantity::J && state.show_ring_band && points.len() >= 2 {
        let mut mesh = egui::epaint::Mesh::default();
        let band_color = t.accent.gamma_multiply(0.16);
        for pair in points.windows(2) {
            let (Some(&(i0, x_a, _)), Some(&(i1, x_b, _))) = (pair.first(), pair.get(1)) else { continue };
            let (Some(p0), Some(p1)) = (profiles.get(i0), profiles.get(i1)) else { continue };
            if !(p0.j_min.is_finite() && p0.j_max.is_finite() && p1.j_min.is_finite() && p1.j_max.is_finite()) {
                continue;
            }
            let a_lo = map(x_a, p0.j_min);
            let a_hi = map(x_a, p0.j_max);
            let b_lo = map(x_b, p1.j_min);
            let b_hi = map(x_b, p1.j_max);
            let base = mesh.vertices.len() as u32;
            for pt in [a_lo, a_hi, b_hi, b_lo] {
                mesh.vertices.push(egui::epaint::Vertex { pos: pt, uv: egui::epaint::WHITE_UV, color: band_color });
            }
            mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        if !mesh.is_empty() {
            painter.add(egui::Shape::mesh(mesh));
        }
    }

    let screen_pts: Vec<(usize, Pos2)> = points.iter().map(|&(i, x, y)| (i, map(x, y))).collect();
    if screen_pts.len() >= 2 {
        painter.add(egui::Shape::line(screen_pts.iter().map(|(_, p)| *p).collect(), Stroke::new(1.6, t.accent)));
    }

    let pointer = response.hover_pos().filter(|p| rect.contains(*p));
    let hovered_idx = pointer.and_then(|ptr| {
        screen_pts
            .iter()
            .filter_map(|&(i, pt)| {
                let d = ptr.distance(pt);
                (d <= HIT_RADIUS_PX * 1.8).then_some((i, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    });

    if response.hovered() {
        state.hovered_domain = hovered_idx.and_then(|i| profiles.get(i)).map(|p| p.domain_id.clone());
    } else if state.hovered_domain.is_some() {
        state.hovered_domain = None;
    }

    for &(i, pt) in &screen_pts {
        let Some(p) = profiles.get(i) else { continue };
        let col = spread_color(p.spread_status, t);
        let is_selected = state.selected_domain.as_deref() == Some(p.domain_id.as_str());
        let is_hovered = hovered_idx == Some(i);
        painter.circle(pt, if is_selected { 4.5 } else { 3.5 }, col, Stroke::new(1.0, t.overlay_text));
        if is_hovered {
            painter.circle_stroke(pt, 6.5, Stroke::new(1.5, t.pick_hover));
        }
        if is_selected {
            painter.circle_stroke(pt, 7.5, Stroke::new(2.0, t.pick_selected));
        }
    }

    if let Some(i) = hovered_idx
        && let Some(p) = profiles.get(i)
        && let Some((_, pt)) = screen_pts.iter().find(|&&(idx, _)| idx == i)
    {
        painter.line_segment([pos2(pt.x, rect.top()), pos2(pt.x, rect.bottom())], Stroke::new(1.0, t.border));
        let j_unit = plot.units.symbol(Quantity::ForcePerLength);
        let s_text = p.s_length.map_or_else(|| format!("s/L {}", number(p.s_norm)), |s| with_unit(number(s), Some(len_unit)));
        let spread_pct = p.ring_spread.filter(|v| v.is_finite()).map_or_else(|| "—".into(), |s| format!("{:.1}%", s * 100.0));
        let mut tip = format!(
            "{} ({s_text})\nJ = {} ({}..{})\nRings: {}/{} · Spread {spread_pct} ({})",
            p.domain_id,
            with_unit(number(p.j_mean), Some(j_unit)),
            number(p.j_min),
            number(p.j_max),
            p.kept_rings,
            p.total_rings,
            spread_label(p.spread_status)
        );
        if let Some(ki) = p.k_i_mean {
            tip.push_str(&format!("\nK_I = {}", with_unit(number(ki), Some(k_unit.as_str()))));
        }
        if let Some(kii) = p.k_ii_mean {
            tip.push_str(&format!("\nK_II = {}", with_unit(number(kii), Some(k_unit.as_str()))));
        }
        if let Some(kiii) = p.k_iii_mean {
            tip.push_str(&format!("\nK_III = {}", with_unit(number(kiii), Some(k_unit.as_str()))));
        }
        if let Some(kj) = p.k_j_plane_strain {
            tip.push_str(&format!("\nK_J = {}", with_unit(number(kj), Some(k_unit.as_str()))));
        }
        if let Some(t11) = p.t_11_mean {
            tip.push_str(&format!("\nT_11 = {}", with_unit(number(t11), Some(plot.units.symbol(Quantity::Pressure)))));
        }
        if let Some(t33) = p.t_33_mean {
            tip.push_str(&format!("\nT_33 = {}", with_unit(number(t33), Some(plot.units.symbol(Quantity::Pressure)))));
        }
        if let Some(st) = p.interaction_stress_state {
            tip.push_str(&format!("\nStress state: {}", stress_state_label(st)));
        }
        tip.push_str("\nClick to focus in 3D");
        response.clone().on_hover_text(tip);
    }

    if response.clicked()
        && let Some(ptr) = response.interact_pointer_pos()
    {
        let hit = screen_pts
            .iter()
            .filter_map(|&(i, pt)| {
                let d = ptr.distance(pt);
                (d <= HIT_RADIUS_PX * 1.8).then_some((i, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i);
        if let Some(i) = hit
            && let Some(prof) = profiles.get(i)
        {
            state.selected_domain = Some(prof.domain_id.clone());
            *clicked_station = Some(prof.clone());
        }
    }

    // Selected station summary line beneath the chart.
    if let Some(sel) = state.selected_domain.as_deref().and_then(|id| profiles.iter().find(|p| p.domain_id == id)).or_else(|| profiles.first()) {
        let node_txt = sel.focus_node.map_or_else(|| "—".into(), |n| format!("node {n}"));
        let j_unit = plot.units.symbol(Quantity::ForcePerLength);
        let val = state.quantity.value(sel).map_or_else(|| "—".into(), |v| with_unit(number(v), Some(y_unit.as_str())));
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(format!(
                    "Selected {}: {node_txt} · {} = {val} · J = {}",
                    sel.domain_id,
                    state.quantity.label(),
                    with_unit(number(sel.j_mean), Some(j_unit))
                ))
                .small()
                .monospace()
                .color(t.text),
            );
            if plot.frame().is_some_and(|(k, _, n)| k + 1 < n) {
                ui.label(RichText::new("(Node probe applies to final state)").small().color(t.text_dim));
            }
            ui.label(RichText::new(LOCAL_AXIS_LEGEND).small().color(t.text_dim));
        });
    }
}

fn draw_ring_convergence_section(ui: &mut egui::Ui, state: &mut FfsState, report: &FfsReport, plot: &Plot, t: &Tokens) {
    let profiles = &report.active_profiles;
    let j_unit = plot.units.symbol(Quantity::ForcePerLength);
    let p_unit = plot.units.symbol(Quantity::Pressure);
    let (_, k_unit) = k_scale_and_unit(&plot.units);

    let sel_idx = state.selected_domain.as_deref().and_then(|id| profiles.iter().position(|p| p.domain_id == id)).unwrap_or(0);
    let prof = profiles.get(sel_idx);

    ui.horizontal(|ui| {
        ui.label(RichText::new("Ring convergence").strong());
        ui.label(RichText::new(format!("[{j_unit}]")).small().color(t.text_dim));
        if let Some(prof) = prof {
            if profiles.len() > 1 {
                let mut active_id = prof.domain_id.clone();
                egui::ComboBox::from_id_salt("fc_ffs_ring_dom").selected_text(&active_id).width(104.0).show_ui(ui, |ui| {
                    for p in profiles {
                        ui.selectable_value(&mut active_id, p.domain_id.clone(), &p.domain_id);
                    }
                });
                if active_id != prof.domain_id {
                    state.selected_domain = Some(active_id);
                }
            } else {
                ui.label(RichText::new(&prof.domain_id).small().color(t.text_dim));
            }
            let spread_pct = prof.ring_spread.filter(|v| v.is_finite()).map_or_else(|| "—".into(), |s| format!("{:.1}%", s * 100.0));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("Spread: {} ({spread_pct})", spread_label(prof.spread_status)))
                        .small()
                        .monospace()
                        .color(spread_color(prof.spread_status, t)),
                );
            });
        } else {
            ui.label(RichText::new("—").small().color(t.text_dim));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new("Spread: —").small().monospace().color(t.text_dim));
            });
        }
    });

    let Some(prof) = prof else {
        crate::ffs_charts::draw_empty_chart_box(
            ui,
            PLOT_HEIGHT + AXIS_BOTTOM,
            "No fracture domains were evaluated on this frame; use the status bar above or switch to Load History.",
            t,
        );
        return;
    };

    let ring_pts: Vec<(usize, &RingSample, f64, bool)> =
        prof.rings.iter().enumerate().filter(|(_, r)| r.j.is_finite()).map(|(i, r)| (i, r, r.j, !prof.excluded_rings.contains(&r.ring))).collect();

    if ring_pts.is_empty() {
        crate::ffs_charts::draw_empty_chart_box(ui, PLOT_HEIGHT + AXIS_BOTTOM, "No per-ring domain integral values available for this station.", t);
        return;
    }

    let (outer, response) = ui.allocate_exact_size(vec2(ui.available_width().max(120.0), PLOT_HEIGHT + AXIS_BOTTOM), egui::Sense::hover());
    let rect = Rect::from_min_max(outer.min + vec2(AXIS_LEFT, AXIS_TOP), outer.max - vec2(AXIS_RIGHT, AXIS_BOTTOM));
    let painter = ui.painter_at(outer);
    painter.rect_filled(rect, 3.0, t.field);
    painter.rect_stroke(rect, 3.0, Stroke::new(1.0, t.border), egui::StrokeKind::Inside);

    let (mut x0, mut x1) = ring_pts.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &(_, r, _, _)| {
        let rx = r.ring as f64;
        (a.min(rx), b.max(rx))
    });
    if !(x0 < x1) {
        x0 -= 0.5;
        x1 += 0.5;
    } else {
        x0 -= 0.25;
        x1 += 0.25;
    }

    let (mut y0, mut y1) = ring_pts.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &(_, _, y, _)| (a.min(y), b.max(y)));
    if prof.j_mean.is_finite() {
        y0 = y0.min(prof.j_mean);
        y1 = y1.max(prof.j_mean);
    }
    if !(y0 < y1) {
        let pad = y0.abs().max(1.0) * 0.1;
        y0 -= pad;
        y1 += pad;
    } else {
        let pad = (y1 - y0) * 0.1;
        y0 -= pad;
        y1 += pad;
    }

    let map = |x: f64, y: f64| -> Pos2 {
        let tx = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0) as f32;
        let ty = ((y - y0) / (y1 - y0)).clamp(0.0, 1.0) as f32;
        pos2(rect.left() + tx * rect.width(), rect.bottom() - ty * rect.height())
    };

    let small = FontId::proportional(10.0);
    let min_ring = ring_pts.first().map_or(1, |(_, r, _, _)| r.ring);
    let max_ring = ring_pts.last().map_or(min_ring, |(_, r, _, _)| r.ring);
    painter.text(pos2(rect.left() - 4.0, rect.top()), Align2::RIGHT_TOP, number(y1), small.clone(), t.text_dim);
    painter.text(pos2(rect.left() - 4.0, rect.bottom()), Align2::RIGHT_BOTTOM, number(y0), small.clone(), t.text_dim);
    painter.text(pos2(rect.left(), rect.bottom() + 2.0), Align2::LEFT_TOP, format!("Ring {min_ring}"), small.clone(), t.text_dim);
    painter.text(pos2(rect.right(), rect.bottom() + 2.0), Align2::RIGHT_TOP, format!("Ring {max_ring}"), small, t.text_dim);

    if state.show_ring_band && prof.j_min.is_finite() && prof.j_max.is_finite() {
        let band_top = map(x0, prof.j_max).y;
        let band_bot = map(x0, prof.j_min).y;
        let band_rect = Rect::from_min_max(pos2(rect.left(), band_top.min(band_bot)), pos2(rect.right(), band_top.max(band_bot)));
        painter.rect_filled(band_rect, 0.0, t.accent.gamma_multiply(0.14));
    }

    if prof.j_mean.is_finite() {
        let ym = map(x0, prof.j_mean).y;
        painter.line_segment([pos2(rect.left(), ym), pos2(rect.right(), ym)], Stroke::new(1.2, t.ok));
    }

    let screen_pts: Vec<(&RingSample, bool, Pos2)> = ring_pts.iter().map(|&(_, r, j, kept)| (r, kept, map(r.ring as f64, j))).collect();
    if screen_pts.len() >= 2 {
        painter.add(egui::Shape::line(screen_pts.iter().map(|(_, _, p)| *p).collect(), Stroke::new(1.5, t.accent)));
    }

    let hovered_ring = response.hover_pos().filter(|p| rect.contains(*p)).and_then(|ptr| {
        screen_pts
            .iter()
            .filter_map(|&(r, kept, pt)| {
                let d = ptr.distance(pt);
                (d <= HIT_RADIUS_PX * 1.8).then_some((r, kept, pt, d))
            })
            .min_by(|a, b| a.3.total_cmp(&b.3))
    });

    for &(r, kept, pt) in &screen_pts {
        let is_hovered = hovered_ring.is_some_and(|(hr, _, _, _)| hr.ring == r.ring);
        if kept {
            painter.circle(pt, 4.0, t.accent, Stroke::new(1.0, t.overlay_text));
        } else {
            painter.circle(pt, 4.0, t.field, Stroke::new(1.6, t.text_dim));
        }
        if is_hovered {
            painter.circle_stroke(pt, 6.5, Stroke::new(1.5, t.pick_hover));
        }
    }

    if let Some((r, kept, pt, _)) = hovered_ring {
        painter.line_segment([pos2(pt.x, rect.top()), pos2(pt.x, rect.bottom())], Stroke::new(1.0, t.border));
        let tag = if kept { "kept" } else { "excluded" };
        let mut tip = format!("Ring {} ({tag})\nJ = {}", r.ring, with_unit(number(r.j), Some(j_unit)));
        if let Some(ki) = r.k_i {
            tip.push_str(&format!("\nK_I = {}", with_unit(number(ki), Some(k_unit.as_str()))));
        }
        if let Some(kii) = r.k_ii {
            tip.push_str(&format!("\nK_II = {}", with_unit(number(kii), Some(k_unit.as_str()))));
        }
        if let Some(kiii) = r.k_iii {
            tip.push_str(&format!("\nK_III = {}", with_unit(number(kiii), Some(k_unit.as_str()))));
        }
        if let Some(t11) = r.t_11 {
            tip.push_str(&format!("\nT_11 = {}", with_unit(number(t11), Some(p_unit))));
        }
        if let Some(t33) = r.t_33 {
            tip.push_str(&format!("\nT_33 = {}", with_unit(number(t33), Some(p_unit))));
        }
        response.on_hover_text(tip);
    }

    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(format!(
                "Station {}: ● kept ({}) · ○ excluded ({}) · J_mean = {}",
                prof.domain_id,
                prof.kept_rings,
                prof.excluded_rings.len(),
                with_unit(number(prof.j_mean), Some(j_unit))
            ))
            .small()
            .color(t.text),
        );
        ui.label(RichText::new(LOCAL_AXIS_LEGEND).small().color(t.text_dim));
    });
}

fn draw_load_history_section(ui: &mut egui::Ui, state: &FfsState, report: &FfsReport, plot: &Plot, t: &Tokens, sync_frame: &mut Option<usize>) {
    let (_, k_unit) = k_scale_and_unit(&plot.units);
    let y_unit = state.quantity.unit(&plot.units, &k_unit);
    let j_unit = plot.units.symbol(Quantity::ForcePerLength);
    let p_unit = plot.units.symbol(Quantity::Pressure);
    let station_label = report.step_history_domain_id.as_deref().unwrap_or("—");

    ui.horizontal(|ui| {
        ui.label(RichText::new(format!("{} vs. load factor ({station_label})", state.quantity.label())).strong());
        ui.label(RichText::new(format!("[{y_unit}]")).small().color(t.text_dim));
    });

    let points: Vec<(&StepStationPoint, f64, f64)> = report
        .step_history
        .iter()
        .filter_map(|pt| {
            let y = state.quantity.history_value(pt)?;
            (pt.load_factor.is_finite() && y.is_finite()).then_some((pt, pt.load_factor, y))
        })
        .collect();

    if points.is_empty() {
        let msg = format!("{} load history is unavailable for this solve (switch quantity or enable interaction_integral).", state.quantity.label());
        crate::ffs_charts::draw_empty_chart_box(ui, PLOT_HEIGHT + AXIS_BOTTOM, &msg, t);
        return;
    }

    let (outer, response) = ui.allocate_exact_size(vec2(ui.available_width().max(120.0), PLOT_HEIGHT + AXIS_BOTTOM), egui::Sense::click());
    let rect = Rect::from_min_max(outer.min + vec2(AXIS_LEFT, AXIS_TOP), outer.max - vec2(AXIS_RIGHT, AXIS_BOTTOM));
    let painter = ui.painter_at(outer);
    painter.rect_filled(rect, 3.0, t.field);
    painter.rect_stroke(rect, 3.0, Stroke::new(1.0, t.border), egui::StrokeKind::Inside);

    let (mut x0, mut x1) = points.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &(_, x, _)| (a.min(x), b.max(x)));
    if !(x0 < x1) {
        x0 -= 0.5;
        x1 += 0.5;
    } else {
        let pad = (x1 - x0) * 0.05;
        x0 -= pad;
        x1 += pad;
    }

    let (mut y0, mut y1) = points.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &(_, _, y)| (a.min(y), b.max(y)));
    if !(y0 < y1) {
        let pad = y0.abs().max(1.0) * 0.1;
        y0 -= pad;
        y1 += pad;
    } else {
        let pad = (y1 - y0) * 0.08;
        y0 -= pad;
        y1 += pad;
    }

    let map = |x: f64, y: f64| -> Pos2 {
        let tx = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0) as f32;
        let ty = ((y - y0) / (y1 - y0)).clamp(0.0, 1.0) as f32;
        pos2(rect.left() + tx * rect.width(), rect.bottom() - ty * rect.height())
    };

    let small = FontId::proportional(10.0);
    painter.text(pos2(rect.left() - 4.0, rect.top()), Align2::RIGHT_TOP, number(y1), small.clone(), t.text_dim);
    painter.text(pos2(rect.left() - 4.0, rect.bottom()), Align2::RIGHT_BOTTOM, number(y0), small.clone(), t.text_dim);
    painter.text(pos2(rect.left(), rect.bottom() + 2.0), Align2::LEFT_TOP, number(x0), small.clone(), t.text_dim);
    painter.text(pos2(rect.right(), rect.bottom() + 2.0), Align2::RIGHT_TOP, format!("{}  λ", number(x1)), small, t.text_dim);

    if y0 < 0.0 && y1 > 0.0 {
        let y_zero = map(x0, 0.0).y;
        painter.line_segment([pos2(rect.left(), y_zero), pos2(rect.right(), y_zero)], Stroke::new(1.0, t.border));
    }

    let screen_pts: Vec<(&StepStationPoint, Pos2)> = points.iter().map(|&(pt, x, y)| (pt, map(x, y))).collect();
    if screen_pts.len() >= 2 {
        painter.add(egui::Shape::line(screen_pts.iter().map(|(_, p)| *p).collect(), Stroke::new(1.6, t.accent)));
    }

    let is_active_pt = |pt: &StepStationPoint| -> bool {
        match report.active_frame {
            Some(f) => pt.frame_index == Some(f),
            None => pt.increment == report.active_warp_step,
        }
    };

    let hovered_pt = response.hover_pos().filter(|p| rect.contains(*p)).and_then(|ptr| {
        screen_pts
            .iter()
            .filter_map(|&(pt, pos)| {
                let d = ptr.distance(pos);
                (d <= HIT_RADIUS_PX * 1.8).then_some((pt, pos, d))
            })
            .min_by(|a, b| a.2.total_cmp(&b.2))
    });

    for &(pt, pos) in &screen_pts {
        let active = is_active_pt(pt);
        let is_hovered = hovered_pt.is_some_and(|(hp, _, _)| hp.increment == pt.increment);
        painter.circle(pos, if active { 5.0 } else { 3.5 }, t.accent, Stroke::new(1.0, t.overlay_text));
        if is_hovered {
            painter.circle_stroke(pos, 6.5, Stroke::new(1.5, t.pick_hover));
        }
        if active {
            painter.circle_stroke(pos, 7.0, Stroke::new(2.0, t.pick_selected));
        }
    }

    if let Some((pt, pos, _)) = hovered_pt {
        painter.line_segment([pos2(pos.x, rect.top()), pos2(pos.x, rect.bottom())], Stroke::new(1.0, t.border));
        let mut tip = format!("Inc {} (λ = {})\nJ = {}", pt.increment, number(pt.load_factor), with_unit(number(pt.j_mean), Some(j_unit)));
        if let Some(ki) = pt.k_i_mean {
            tip.push_str(&format!("\nK_I = {}", with_unit(number(ki), Some(k_unit.as_str()))));
        }
        if let Some(kii) = pt.k_ii_mean {
            tip.push_str(&format!("\nK_II = {}", with_unit(number(kii), Some(k_unit.as_str()))));
        }
        if let Some(kiii) = pt.k_iii_mean {
            tip.push_str(&format!("\nK_III = {}", with_unit(number(kiii), Some(k_unit.as_str()))));
        }
        if let Some(kj) = pt.k_j_plane_strain {
            tip.push_str(&format!("\nK_J (pstrn) = {}", with_unit(number(kj), Some(k_unit.as_str()))));
        }
        if let Some(t11) = pt.t_11_mean {
            tip.push_str(&format!("\nT_11 = {}", with_unit(number(t11), Some(p_unit))));
        }
        if let Some(t33) = pt.t_33_mean {
            tip.push_str(&format!("\nT_33 = {}", with_unit(number(t33), Some(p_unit))));
        }
        if report.is_nonlinear && pt.frame_index.is_some() {
            tip.push_str("\nClick to view increment");
        }
        response.clone().on_hover_text(tip);
    }

    if response.clicked()
        && let Some(ptr) = response.interact_pointer_pos()
    {
        let hit = screen_pts
            .iter()
            .filter_map(|&(pt, pos)| {
                let d = ptr.distance(pos);
                (d <= HIT_RADIUS_PX * 1.8).then_some((pt, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(pt, _)| pt);
        if let Some(pt) = hit
            && report.is_nonlinear
            && let Some(frame) = pt.frame_index
        {
            *sync_frame = Some(frame);
        }
    }

    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(format!("Station {station_label} · {} evaluated increment(s)", report.step_history.len())).small().color(t.text));
        ui.label(RichText::new(LOCAL_AXIS_LEGEND).small().color(t.text_dim));
    });
}

fn draw_fad_inputs(
    ui: &mut egui::Ui,
    state: &mut FfsState,
    defaults: Option<&FfsMaterialDefaults>,
    bc_sets: &[String],
    elastic_steps: &[String],
    units: &DisplaySystem,
    t: &Tokens,
) {
    let (k_scale, k_unit) = k_scale_and_unit(units);
    let p_unit = units.symbol(Quantity::Pressure);
    let f_unit = units.symbol(Quantity::Force);
    let j_unit = units.symbol(Quantity::ForcePerLength);
    let temp_unit = units.symbol(Quantity::Temperature);
    let dt_unit = units.symbol(Quantity::TemperatureDifference);
    let len_unit = units.symbol(Quantity::Length);

    ui.label(RichText::new("API 579-1 Option 1 / 2 / 3 FAD").strong());

    egui::Grid::new("fc_ffs_fad_grid").num_columns(2).spacing(vec2(8.0, 4.0)).show(ui, |ui| {
        label_with_help(
            ui,
            "Option",
            "Option 1: universal lower-bound curve; Option 2: material stress-strain curve; Option 3: elastic-plastic J_e/J_ep curve",
            t,
        );
        ui.horizontal(|ui| {
            ui.selectable_value(&mut state.fad_option, FadOption::Option1, "Option 1");
            ui.selectable_value(&mut state.fad_option, FadOption::Option2, "Option 2");
            ui.selectable_value(&mut state.fad_option, FadOption::Option3, "Option 3");
        });
        ui.end_row();

        if state.fad_option == FadOption::Option2 {
            ui.label(RichText::new("Curve").small().color(t.text_dim));
            egui::ComboBox::from_id_salt("fc_ffs_opt2_src").selected_text(state.option2_source.label()).width(156.0).show_ui(ui, |ui| {
                ui.selectable_value(&mut state.option2_source, Option2SourceChoice::ModelMaterial, Option2SourceChoice::ModelMaterial.label());
                ui.selectable_value(&mut state.option2_source, Option2SourceChoice::RambergOsgood, Option2SourceChoice::RambergOsgood.label());
            });
            ui.end_row();
        }

        if state.fad_option == FadOption::Option3 {
            ui.label(RichText::new("Elastic step").small().color(t.text_dim));
            let estep_label = state.elastic_step.as_deref().unwrap_or("(Single-run Step 1)");
            egui::ComboBox::from_id_salt("fc_ffs_opt3_estep").selected_text(estep_label).width(156.0).show_ui(ui, |ui| {
                ui.selectable_value(&mut state.elastic_step, None, "(Single-run Step 1)");
                for step_name in elastic_steps {
                    ui.selectable_value(&mut state.elastic_step, Some(step_name.clone()), step_name.as_str());
                }
            });
            ui.end_row();

            if state.elastic_step.is_some() {
                ui.label(RichText::new("Load scale s").small().color(t.text_dim));
                plain_num_input(ui, "auto", &mut state.buffers.elastic_load_scale, &mut state.elastic_load_scale, 120.0, NumRule::Positive, None, t);
                ui.end_row();
            }
        }

        label_with_help(
            ui,
            "Load ratio L_r",
            "Primary load ratio source: reference stress σ_ref/σ_ys, direct full-load L_r, or reaction force ratio R/R_L",
            t,
        );
        egui::ComboBox::from_id_salt("fc_ffs_lr_mode").selected_text(state.lr_mode.label()).width(156.0).show_ui(ui, |ui| {
            ui.selectable_value(&mut state.lr_mode, LrModeChoice::ReferenceStress, LrModeChoice::ReferenceStress.label());
            ui.selectable_value(&mut state.lr_mode, LrModeChoice::DirectLoadRatio, LrModeChoice::DirectLoadRatio.label());
            ui.selectable_value(&mut state.lr_mode, LrModeChoice::ReactionRatio, LrModeChoice::ReactionRatio.label());
        });
        ui.end_row();

        match state.lr_mode {
            LrModeChoice::ReferenceStress => {
                ui.label(RichText::new(format!("σ_ref,full [{p_unit}]")).small().color(t.text_dim));
                qty_input(
                    ui,
                    Quantity::Pressure,
                    units,
                    "full-load σ_ref",
                    &mut state.buffers.sigma_ref_full,
                    &mut state.sigma_ref_full_si,
                    120.0,
                    NumRule::Positive,
                    None,
                    t,
                );
                ui.end_row();
            }
            LrModeChoice::DirectLoadRatio => {
                ui.label(RichText::new("L_r,full").small().color(t.text_dim));
                plain_num_input(ui, "full-load L_r", &mut state.buffers.l_r_full, &mut state.l_r_full, 120.0, NumRule::Positive, None, t);
                ui.end_row();
            }
            LrModeChoice::ReactionRatio => {
                ui.label(RichText::new("BC set / comp").small().color(t.text_dim));
                ui.horizontal(|ui| {
                    let sel = if state.bc_set.is_empty() { "Choose…" } else { state.bc_set.as_str() };
                    egui::ComboBox::from_id_salt("fc_ffs_bc_set").selected_text(sel).width(100.0).show_ui(ui, |ui| {
                        for name in bc_sets {
                            ui.selectable_value(&mut state.bc_set, name.clone(), name.as_str());
                        }
                    });
                    egui::ComboBox::from_id_salt("fc_ffs_r_comp")
                        .selected_text(reaction_component_label(state.reaction_component))
                        .width(96.0)
                        .show_ui(ui, |ui| {
                            for comp in [ReactionComponent::Magnitude, ReactionComponent::X, ReactionComponent::Y, ReactionComponent::Z] {
                                ui.selectable_value(&mut state.reaction_component, comp, reaction_component_label(comp));
                            }
                        });
                });
                ui.end_row();

                ui.label(RichText::new(format!("Limit load R_L [{f_unit}]")).small().color(t.text_dim));
                qty_input(
                    ui,
                    Quantity::Force,
                    units,
                    "limit load",
                    &mut state.buffers.limit_load,
                    &mut state.limit_load_si,
                    120.0,
                    NumRule::Positive,
                    None,
                    t,
                );
                ui.end_row();
            }
        }

        label_with_help(
            ui,
            "Toughness",
            "Fracture toughness input: direct K_mat, J_Ic conversion, ASME UCS-66 exemption curve, CVN correlation, or Master Curve T_0",
            t,
        );
        egui::ComboBox::from_id_salt("fc_ffs_tough_mode").selected_text(state.toughness_mode.label()).width(156.0).show_ui(ui, |ui| {
            for mode in ToughnessModeChoice::ALL {
                ui.selectable_value(&mut state.toughness_mode, mode, mode.label());
            }
        });
        ui.end_row();

        match state.toughness_mode {
            ToughnessModeChoice::KMat => {
                ui.label(RichText::new(format!("K_mat [{k_unit}]")).small().color(t.text_dim));
                k_input(ui, k_scale, &k_unit, &mut state.buffers.k_mat, &mut state.k_mat_si, 120.0, NumRule::Positive, t);
                ui.end_row();
            }
            ToughnessModeChoice::JIc => {
                ui.label(RichText::new(format!("J_Ic [{j_unit}]")).small().color(t.text_dim));
                ui.horizontal(|ui| {
                    qty_input(
                        ui,
                        Quantity::ForcePerLength,
                        units,
                        j_unit,
                        &mut state.buffers.j_ic,
                        &mut state.j_ic_si,
                        90.0,
                        NumRule::Positive,
                        None,
                        t,
                    );
                    ui.checkbox(&mut state.j_ic_plane_strain, "Plane strain");
                });
                ui.end_row();
            }
            ToughnessModeChoice::AsmeExemption => {
                ui.label(RichText::new("UCS-66 curve").small().color(t.text_dim));
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("fc_ffs_ucs_curve").selected_text(format!("{:?}", state.ucs_curve)).width(64.0).show_ui(ui, |ui| {
                        for c in [Ucs66Curve::A, Ucs66Curve::B, Ucs66Curve::C, Ucs66Curve::D] {
                            ui.selectable_value(&mut state.ucs_curve, c, format!("Curve {c:?}"));
                        }
                    });
                    ui.checkbox(&mut state.low_sulfur, "Low S (≤0.01%)");
                });
                ui.end_row();

                ui.label(RichText::new(format!("T_assess [{temp_unit}]")).small().color(t.text_dim));
                qty_input(
                    ui,
                    Quantity::Temperature,
                    units,
                    temp_unit,
                    &mut state.buffers.assessment_temp,
                    &mut state.assessment_temp_si,
                    120.0,
                    NumRule::AnyFinite,
                    None,
                    t,
                );
                ui.end_row();
            }
            ToughnessModeChoice::CvnOptionB => {
                ui.label(RichText::new("CVN [J]").small().color(t.text_dim));
                plain_num_input(ui, "J", &mut state.buffers.cvn, &mut state.cvn_j, 120.0, NumRule::Positive, None, t);
                ui.end_row();

                ui.label(RichText::new(format!("T_test [{temp_unit}]")).small().color(t.text_dim));
                qty_input(
                    ui,
                    Quantity::Temperature,
                    units,
                    temp_unit,
                    &mut state.buffers.test_temp,
                    &mut state.test_temp_si,
                    120.0,
                    NumRule::AnyFinite,
                    None,
                    t,
                );
                ui.end_row();

                ui.label(RichText::new(format!("T_assess [{temp_unit}]")).small().color(t.text_dim));
                qty_input(
                    ui,
                    Quantity::Temperature,
                    units,
                    temp_unit,
                    &mut state.buffers.assessment_temp,
                    &mut state.assessment_temp_si,
                    120.0,
                    NumRule::AnyFinite,
                    None,
                    t,
                );
                ui.end_row();

                let len_unit = units.symbol(Quantity::Length);
                ui.label(RichText::new(format!("B_s [{len_unit}]")).small().color(t.text_dim));
                qty_input(
                    ui,
                    Quantity::Length,
                    units,
                    "10 mm",
                    &mut state.buffers.specimen_width,
                    &mut state.specimen_width_si,
                    120.0,
                    NumRule::Positive,
                    None,
                    t,
                );
                ui.end_row();

                ui.label(RichText::new(format!("σ_ys,CVN [{p_unit}]")).small().color(t.text_dim));
                qty_input(
                    ui,
                    Quantity::Pressure,
                    units,
                    "optional",
                    &mut state.buffers.cvn_sigma_ys,
                    &mut state.cvn_sigma_ys_si,
                    120.0,
                    NumRule::Positive,
                    None,
                    t,
                );
                ui.end_row();
            }
            ToughnessModeChoice::CvnOptionC => {
                ui.label(RichText::new(format!("T_28J [{temp_unit}]")).small().color(t.text_dim));
                qty_input(
                    ui,
                    Quantity::Temperature,
                    units,
                    temp_unit,
                    &mut state.buffers.t_28j,
                    &mut state.t_28j_si,
                    120.0,
                    NumRule::AnyFinite,
                    None,
                    t,
                );
                ui.end_row();

                ui.label(RichText::new("C_V-US [J]").small().color(t.text_dim));
                plain_num_input(ui, "optional J", &mut state.buffers.cv_us, &mut state.cv_us_j, 120.0, NumRule::Positive, None, t);
                ui.end_row();

                ui.label(RichText::new(format!("T_assess [{temp_unit}]")).small().color(t.text_dim));
                qty_input(
                    ui,
                    Quantity::Temperature,
                    units,
                    temp_unit,
                    &mut state.buffers.assessment_temp,
                    &mut state.assessment_temp_si,
                    120.0,
                    NumRule::AnyFinite,
                    None,
                    t,
                );
                ui.end_row();
            }
            ToughnessModeChoice::MasterCurve => {
                ui.label(RichText::new(format!("T_0 [{temp_unit}]")).small().color(t.text_dim));
                qty_input(ui, Quantity::Temperature, units, temp_unit, &mut state.buffers.t_0, &mut state.t_0_si, 120.0, NumRule::AnyFinite, None, t);
                ui.end_row();

                ui.label(RichText::new(format!("T_assess [{temp_unit}]")).small().color(t.text_dim));
                qty_input(
                    ui,
                    Quantity::Temperature,
                    units,
                    temp_unit,
                    &mut state.buffers.assessment_temp,
                    &mut state.assessment_temp_si,
                    120.0,
                    NumRule::AnyFinite,
                    None,
                    t,
                );
                ui.end_row();
            }
        }
    });

    if state.fad_option == FadOption::Option2 && state.option2_source == Option2SourceChoice::RambergOsgood {
        let ro_invalid = validate_buf(&state.buffers.ramberg_alpha, NumRule::Positive).is_some()
            || validate_buf(&state.buffers.ramberg_n, NumRule::Positive).is_some();
        let ro_open = state.ramberg_alpha != Some(1.0) || state.ramberg_n != Some(5.0) || ro_invalid;
        egui::CollapsingHeader::new(RichText::new("Ramberg–Osgood parameters").small().color(t.text_dim))
            .id_salt("fc_ffs_ro_params")
            .default_open(ro_open)
            .show(ui, |ui| {
                egui::Grid::new("fc_ffs_ro_grid").num_columns(2).spacing(vec2(8.0, 4.0)).show(ui, |ui| {
                    ui.label(RichText::new("α / n").small().color(t.text_dim));
                    ui.horizontal(|ui| {
                        plain_num_input(ui, "α", &mut state.buffers.ramberg_alpha, &mut state.ramberg_alpha, 56.0, NumRule::Positive, None, t);
                        plain_num_input(ui, "n", &mut state.buffers.ramberg_n, &mut state.ramberg_n, 56.0, NumRule::Positive, None, t);
                    });
                    ui.end_row();
                });
            });
    }

    let mat_overrides_open = state.has_invalid_override_buffers()
        || state.temp_source != TempSource::Scalar
        || state.kr_source != KrSource::Auto
        || state.station_mode != StationModeChoice::Governing
        || state.mixed_mode
        || state.upper_shelf_cap != UpperShelfCapChoice::None
        || state.constraint != ConstraintChoice::None
        || state.b_eff_si.is_some()
        || state.toughness_prob.is_some()
        || state.sigma_ys_si.is_some()
        || state.sigma_uts_si.is_some()
        || state.l_r_max.is_some()
        || state.young_si.is_some()
        || state.poisson.is_some();
    egui::CollapsingHeader::new(RichText::new("Material & curve overrides").small().color(t.text_dim))
        .id_salt("fc_ffs_adv_mat")
        .default_open(mat_overrides_open)
        .show(ui, |ui| {
            egui::Grid::new("fc_ffs_adv_mat_grid").num_columns(2).spacing(vec2(8.0, 4.0)).show(ui, |ui| {
                label_with_help(
                    ui,
                    "Temp source",
                    "Use a single scalar assessment temperature or evaluate toughness from per-station nodal temperatures",
                    t,
                );
                let ts_label = match state.temp_source {
                    TempSource::Scalar => "Scalar",
                    TempSource::StationField => "Station field",
                };
                egui::ComboBox::from_id_salt("fc_ffs_temp_source").selected_text(ts_label).width(168.0).show_ui(ui, |ui| {
                    ui.selectable_value(&mut state.temp_source, TempSource::Scalar, "Scalar");
                    ui.selectable_value(&mut state.temp_source, TempSource::StationField, "Station field");
                });
                ui.end_row();

                ui.label(RichText::new("K_r source").small().color(t.text_dim));
                if state.fad_option == FadOption::Option3 {
                    ui.add_enabled_ui(false, |ui| {
                        let mut locked = KrSource::ElasticJe;
                        egui::ComboBox::from_id_salt("fc_ffs_kr_src_opt3").selected_text(kr_source_label(KrSource::ElasticJe)).width(168.0).show_ui(
                            ui,
                            |ui| {
                                ui.selectable_value(&mut locked, KrSource::ElasticJe, kr_source_label(KrSource::ElasticJe));
                            },
                        );
                    })
                    .response
                    .on_disabled_hover_text("Option 3 FAD locks K_r to sqrt(E' J_e) / K_mat so K_r <= sqrt(J_e / J_ep) <=> J_ep <= J_mat");
                } else {
                    let display_kr = if state.kr_source == KrSource::ElasticJe { KrSource::Auto } else { state.kr_source };
                    egui::ComboBox::from_id_salt("fc_ffs_kr_src").selected_text(kr_source_label(display_kr)).width(168.0).show_ui(ui, |ui| {
                        for ks in
                            [KrSource::Auto, KrSource::ElasticKi, KrSource::LinearScaledStep1Ki, KrSource::KjPlaneStrain, KrSource::KjPlaneStress]
                        {
                            ui.selectable_value(&mut state.kr_source, ks, kr_source_label(ks));
                        }
                    });
                }
                ui.end_row();

                ui.label(RichText::new("Station mode").small().color(t.text_dim));
                egui::ComboBox::from_id_salt("fc_ffs_st_mode").selected_text(state.station_mode.label()).width(168.0).show_ui(ui, |ui| {
                    ui.selectable_value(&mut state.station_mode, StationModeChoice::Governing, StationModeChoice::Governing.label());
                    ui.selectable_value(&mut state.station_mode, StationModeChoice::SelectedStation, StationModeChoice::SelectedStation.label());
                    ui.selectable_value(&mut state.station_mode, StationModeChoice::Annex9I, StationModeChoice::Annex9I.label());
                });
                ui.end_row();

                ui.label(RichText::new("Mixed-mode").small().color(t.text_dim));
                ui.checkbox(&mut state.mixed_mode, "Coplanar K_eff (K_II, K_III)");
                ui.end_row();

                ui.label(RichText::new("Upper-shelf cap").small().color(t.text_dim));
                egui::ComboBox::from_id_salt("fc_ffs_usc").selected_text(state.upper_shelf_cap.label()).width(168.0).show_ui(ui, |ui| {
                    ui.selectable_value(&mut state.upper_shelf_cap, UpperShelfCapChoice::None, UpperShelfCapChoice::None.label());
                    ui.selectable_value(&mut state.upper_shelf_cap, UpperShelfCapChoice::Fixed, UpperShelfCapChoice::Fixed.label());
                    ui.selectable_value(&mut state.upper_shelf_cap, UpperShelfCapChoice::WallinJ1mm, UpperShelfCapChoice::WallinJ1mm.label());
                });
                ui.end_row();

                match state.upper_shelf_cap {
                    UpperShelfCapChoice::None => {}
                    UpperShelfCapChoice::Fixed => {
                        ui.label(RichText::new(format!("K_max [{k_unit}]")).small().color(t.text_dim));
                        k_input(ui, k_scale, &k_unit, &mut state.buffers.k_max, &mut state.k_max_si, 110.0, NumRule::Positive, t);
                        ui.end_row();
                    }
                    UpperShelfCapChoice::WallinJ1mm => {
                        ui.label(RichText::new("C_V-US [J]").small().color(t.text_dim));
                        ui.horizontal(|ui| {
                            plain_num_input(
                                ui,
                                "J",
                                &mut state.buffers.wallin_use_energy,
                                &mut state.wallin_use_energy_j,
                                80.0,
                                NumRule::Positive,
                                None,
                                t,
                            );
                            ui.checkbox(&mut state.wallin_lower_bound_5pct, "5% LB");
                        });
                        ui.end_row();
                    }
                }

                ui.label(RichText::new("Constraint").small().color(t.text_dim));
                egui::ComboBox::from_id_salt("fc_ffs_constraint").selected_text(state.constraint.label()).width(168.0).show_ui(ui, |ui| {
                    ui.selectable_value(&mut state.constraint, ConstraintChoice::None, ConstraintChoice::None.label());
                    ui.selectable_value(&mut state.constraint, ConstraintChoice::Api579Annex9H, ConstraintChoice::Api579Annex9H.label());
                });
                ui.end_row();

                if state.constraint == ConstraintChoice::Api579Annex9H {
                    ui.label(RichText::new(format!("ΔT_0,min [{dt_unit}]")).small().color(t.text_dim));
                    qty_input(
                        ui,
                        Quantity::TemperatureDifference,
                        units,
                        "optional ≤ 0",
                        &mut state.buffers.delta_t0_min,
                        &mut state.delta_t0_min_si,
                        110.0,
                        NumRule::NonPositive,
                        None,
                        t,
                    );
                    ui.end_row();
                }

                ui.label(RichText::new(format!("B_eff [{len_unit}] / P_f")).small().color(t.text_dim));
                ui.horizontal(|ui| {
                    qty_input(ui, Quantity::Length, units, "25 mm", &mut state.buffers.b_eff, &mut state.b_eff_si, 64.0, NumRule::Positive, None, t);
                    plain_num_input(ui, "0.05", &mut state.buffers.toughness_prob, &mut state.toughness_prob, 52.0, NumRule::UnitOpen, None, t);
                });
                ui.end_row();

                let ys_hint = defaults
                    .and_then(|d| d.sigma_ys)
                    .and_then(|v| units.express(Quantity::Pressure, v).ok())
                    .map_or_else(|| "auto".to_string(), number);
                ui.label(RichText::new(format!("σ_ys [{p_unit}]")).small().color(t.text_dim));
                qty_input(
                    ui,
                    Quantity::Pressure,
                    units,
                    &ys_hint,
                    &mut state.buffers.sigma_ys,
                    &mut state.sigma_ys_si,
                    110.0,
                    NumRule::Positive,
                    None,
                    t,
                );
                ui.end_row();

                ui.label(RichText::new(format!("σ_uts [{p_unit}]")).small().color(t.text_dim));
                qty_input(
                    ui,
                    Quantity::Pressure,
                    units,
                    "optional",
                    &mut state.buffers.sigma_uts,
                    &mut state.sigma_uts_si,
                    110.0,
                    NumRule::Positive,
                    None,
                    t,
                );
                ui.end_row();

                ui.label(RichText::new("L_r,max").small().color(t.text_dim));
                plain_num_input(ui, "auto", &mut state.buffers.l_r_max, &mut state.l_r_max, 110.0, NumRule::Positive, None, t);
                ui.end_row();

                let e_hint =
                    defaults.and_then(|d| d.young).and_then(|v| units.express(Quantity::Pressure, v).ok()).map_or_else(|| "auto".to_string(), number);
                ui.label(RichText::new(format!("E [{p_unit}]")).small().color(t.text_dim));
                qty_input(ui, Quantity::Pressure, units, &e_hint, &mut state.buffers.young, &mut state.young_si, 110.0, NumRule::Positive, None, t);
                ui.end_row();

                let nu_hint = defaults.and_then(|d| d.poisson).map_or_else(|| "auto".to_string(), number);
                ui.label(RichText::new("ν").small().color(t.text_dim));
                plain_num_input(ui, &nu_hint, &mut state.buffers.poisson, &mut state.poisson, 110.0, NumRule::Poisson, None, t);
                ui.end_row();
            });
        });

    egui::CollapsingHeader::new(RichText::new("Method A partial safety factors").small().color(t.text_dim))
        .id_salt("fc_ffs_adv_psf")
        .default_open(state.method_a_enabled || state.has_invalid_psf_buffers())
        .show(ui, |ui| {
            egui::Grid::new("fc_ffs_adv_psf_grid").num_columns(2).spacing(vec2(8.0, 4.0)).show(ui, |ui| {
                ui.label(RichText::new("Method A PSFs").small().color(t.text_dim));
                ui.checkbox(&mut state.method_a_enabled, "Enable PSF_p / PSF_sr / PSF_K");
                ui.end_row();
                if state.method_a_enabled {
                    ui.label(RichText::new("PSF p / sr / K").small().color(t.text_dim));
                    ui.horizontal(|ui| {
                        plain_num_input(ui, "1.0", &mut state.buffers.psf_p, &mut state.psf_p, 42.0, NumRule::Positive, None, t);
                        plain_num_input(ui, "1.0", &mut state.buffers.psf_sr, &mut state.psf_sr, 42.0, NumRule::Positive, None, t);
                        plain_num_input(ui, "1.0", &mut state.buffers.psf_k, &mut state.psf_k, 42.0, NumRule::Positive, None, t);
                    });
                    ui.end_row();
                }
            });
        });

    egui::CollapsingHeader::new(RichText::new("Secondary / residual stress (Φ)").small().color(t.text_dim))
        .id_salt("fc_ffs_adv_sec")
        .default_open(state.secondary_enabled || state.has_invalid_secondary_buffers())
        .show(ui, |ui| {
            egui::Grid::new("fc_ffs_adv_sec_grid").num_columns(2).spacing(vec2(8.0, 4.0)).show(ui, |ui| {
                ui.label(RichText::new("Secondary override").small().color(t.text_dim));
                ui.checkbox(&mut state.secondary_enabled, "Manual K_I^SR / σ_ref^SR (Φ)");
                ui.end_row();
                if state.secondary_enabled {
                    label_with_help(
                        ui,
                        "Mode / Scaling",
                        "Additive adds K_I^SR directly; Partitioned applies the API 579 Annex 9D plasticity interaction factor Φ",
                        t,
                    );
                    ui.horizontal(|ui| {
                        egui::ComboBox::from_id_salt("fc_ffs_sec_mode")
                            .selected_text(match state.sec_mode {
                                SecondaryMode::Additive => "Additive",
                                SecondaryMode::Partitioned => "Partitioned",
                            })
                            .width(86.0)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut state.sec_mode, SecondaryMode::Additive, "Additive");
                                ui.selectable_value(&mut state.sec_mode, SecondaryMode::Partitioned, "Partitioned");
                            });
                        egui::ComboBox::from_id_salt("fc_ffs_sec_scale")
                            .selected_text(match state.sec_scaling {
                                SecondaryScaling::Constant => "Constant",
                                SecondaryScaling::ProportionalToLoadFactor => "Prop. λ",
                            })
                            .width(78.0)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut state.sec_scaling, SecondaryScaling::Constant, "Constant");
                                ui.selectable_value(&mut state.sec_scaling, SecondaryScaling::ProportionalToLoadFactor, "Prop. λ");
                            });
                    });
                    ui.end_row();

                    ui.label(RichText::new(format!("K_I^SR [{k_unit}]")).small().color(t.text_dim));
                    k_input(ui, k_scale, &k_unit, &mut state.buffers.k_i_sr, &mut state.k_i_sr_si, 110.0, NumRule::AnyFinite, t);
                    ui.end_row();

                    ui.label(RichText::new(format!("σ_ref^SR [{p_unit}]")).small().color(t.text_dim));
                    qty_input(
                        ui,
                        Quantity::Pressure,
                        units,
                        "≥ 0",
                        &mut state.buffers.sigma_ref_sr,
                        &mut state.sigma_ref_sr_si,
                        110.0,
                        NumRule::NonNegative,
                        None,
                        t,
                    );
                    ui.end_row();

                    ui.label(RichText::new(format!("T_11^SR [{p_unit}]")).small().color(t.text_dim));
                    qty_input(
                        ui,
                        Quantity::Pressure,
                        units,
                        "optional",
                        &mut state.buffers.t_11_sr,
                        &mut state.t_11_sr_si,
                        110.0,
                        NumRule::AnyFinite,
                        None,
                        t,
                    );
                    ui.end_row();

                    ui.label(RichText::new(format!("Flaw size a [{len_unit}]")).small().color(t.text_dim));
                    ui.horizontal(|ui| {
                        qty_input(
                            ui,
                            Quantity::Length,
                            units,
                            "optional",
                            &mut state.buffers.flaw_size,
                            &mut state.flaw_size_si,
                            74.0,
                            NumRule::Positive,
                            None,
                            t,
                        );
                        ui.checkbox(&mut state.sec_plane_strain, "PE");
                    });
                    ui.end_row();
                }
            });
        });
}

fn draw_mat_inputs(ui: &mut egui::Ui, state: &mut FfsState, units: &DisplaySystem, t: &Tokens) {
    let temp_unit = units.symbol(Quantity::Temperature);
    let p_unit = units.symbol(Quantity::Pressure);
    let range_err = mat_temp_range_error(&state.buffers, state.mat_t_min_si, state.mat_t_max_si);
    ui.label(RichText::new("API 579-1 Annex 9J MAT / MPT Sweep").strong());
    egui::Grid::new("fc_ffs_mat_grid").num_columns(2).spacing(vec2(8.0, 4.0)).show(ui, |ui| {
        ui.label(RichText::new(format!("T_min [{temp_unit}]")).small().color(t.text_dim));
        qty_input(
            ui,
            Quantity::Temperature,
            units,
            temp_unit,
            &mut state.buffers.mat_t_min,
            &mut state.mat_t_min_si,
            110.0,
            NumRule::AnyFinite,
            range_err,
            t,
        );
        ui.end_row();

        ui.label(RichText::new(format!("T_max [{temp_unit}]")).small().color(t.text_dim));
        qty_input(
            ui,
            Quantity::Temperature,
            units,
            temp_unit,
            &mut state.buffers.mat_t_max,
            &mut state.mat_t_max_si,
            110.0,
            NumRule::AnyFinite,
            range_err,
            t,
        );
        ui.end_row();

        ui.label(RichText::new("Sweep points").small().color(t.text_dim));
        ui.vertical(|ui| {
            let mut n = state.mat_n_points.clamp(2, 100);
            if ui.add(egui::DragValue::new(&mut n).range(2..=100)).changed() {
                state.mat_n_points = n;
            }
            if state.mat_n_points < 2 {
                ui.label(RichText::new("Must be ≥ 2").small().color(t.error));
            }
        });
        ui.end_row();
    });

    let p_ref_open = state.mat_ref_pressure_si.is_some() || validate_buf(&state.buffers.mat_ref_pressure, NumRule::Positive).is_some();
    egui::CollapsingHeader::new(RichText::new("Reference pressure override").small().color(t.text_dim))
        .id_salt("fc_ffs_mat_pref")
        .default_open(p_ref_open)
        .show(ui, |ui| {
            egui::Grid::new("fc_ffs_mat_pref_grid").num_columns(2).spacing(vec2(8.0, 4.0)).show(ui, |ui| {
                ui.label(RichText::new(format!("P_ref [{p_unit}]")).small().color(t.text_dim));
                qty_input(
                    ui,
                    Quantity::Pressure,
                    units,
                    "optional",
                    &mut state.buffers.mat_ref_pressure,
                    &mut state.mat_ref_pressure_si,
                    110.0,
                    NumRule::Positive,
                    None,
                    t,
                );
                ui.end_row();
            });
        });
    ui.add_space(6.0);
}

fn draw_mat_chart_pane(ui: &mut egui::Ui, report: Option<&MatReport>, units: &DisplaySystem, mat_incomplete: bool, chart_height: f32, t: &Tokens) {
    if mat_incomplete {
        ui.label(RichText::new("Enter temperature range, load ratio, and Annex 9F toughness to run MAT/MPT sweep").small().color(t.text_dim));
        return;
    }
    let Some(report) = report else {
        ui.label(RichText::new("Waiting for MAT/MPT evaluation…").small().color(t.text_dim));
        return;
    };

    let temp_unit = units.symbol(Quantity::Temperature);
    let p_unit = units.symbol(Quantity::Pressure);
    let (_, k_unit) = k_scale_and_unit(units);

    let step_label = match report.active_frame {
        Some(f) => format!("Step {} (Frame {f})", report.step),
        None => format!("Step {} (Inc {})", report.step, report.active_warp_step),
    };
    let mat_text = report.mat_k.map_or_else(|| "Not reached in sweep".to_string(), |v| with_unit(number(v), Some(temp_unit)));
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(step_label).small().color(t.text_dim));
        ui.separator();
        ui.label(RichText::new(format!("MAT: {mat_text}")).strong().monospace().color(if report.mat_k.is_some() { t.accent } else { t.warm }));
    });
    ui.add_space(4.0);

    crate::ffs_charts::draw_mat_mpt_chart(ui, report, units, chart_height, t);
    ui.add_space(4.0);

    let has_p_allow = report.points.iter().any(|p| p.p_allow_pa.is_some());
    egui::CollapsingHeader::new("Sweep table").default_open(false).show(ui, |ui| {
        egui::Grid::new("fc_ffs_mat_table").striped(true).num_columns(if has_p_allow { 5 } else { 4 }).spacing(vec2(10.0, 2.0)).show(ui, |ui| {
            ui.label(RichText::new(format!("T [{temp_unit}]")).small().strong());
            ui.label(RichText::new(format!("K_mat [{k_unit}]")).small().strong());
            ui.label(RichText::new("λ_max").small().strong());
            if has_p_allow {
                ui.label(RichText::new(format!("P_allow [{p_unit}]")).small().strong());
            }
            ui.label(RichText::new("Status").small().strong());
            ui.end_row();

            for pt in &report.points {
                ui.label(RichText::new(number(pt.temp_k)).small().monospace());
                ui.label(RichText::new(number(pt.k_mat_pa_sqrt_m)).small().monospace());
                ui.label(RichText::new(pt.max_load_factor.map_or_else(|| "—".to_string(), number)).small().monospace());
                if has_p_allow {
                    ui.label(RichText::new(pt.p_allow_pa.map_or_else(|| "—".to_string(), number)).small().monospace());
                }
                let (st_txt, st_col) = match pt.status {
                    MatPointStatus::Converged => ("Converged", t.text),
                    MatPointStatus::LimitLoadGoverned => ("Limit load", t.accent),
                    MatPointStatus::SecondaryFractureAtZeroLoad => ("Sec. fracture (λ=0)", t.error),
                    MatPointStatus::DidNotConverge => ("Did not converge", t.warm),
                };
                ui.label(RichText::new(st_txt).small().color(st_col));
                ui.end_row();
            }
        });
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_fad_chart_pane(
    ui: &mut egui::Ui,
    state: &mut FfsState,
    report: &FfsReport,
    units: &DisplaySystem,
    fad_incomplete: bool,
    chart_height: f32,
    t: &Tokens,
    clicked_station: &mut Option<StationProfile>,
    sync_frame: &mut Option<usize>,
) {
    if fad_incomplete {
        ui.label(RichText::new("Enter load ratio and toughness to evaluate API 579 FAD").small().color(t.text_dim));
        return;
    }

    let Some(fad) = report.fad.as_ref() else { return };
    let (_, k_unit) = k_scale_and_unit(units);
    draw_fad_chart(ui, state, report, fad, units, &k_unit, chart_height, t, clicked_station, sync_frame);
}

#[allow(clippy::too_many_arguments)]
fn draw_fad_chart(
    ui: &mut egui::Ui,
    state: &mut FfsState,
    report: &FfsReport,
    fad: &FadSummary,
    units: &DisplaySystem,
    k_unit: &str,
    chart_height: f32,
    t: &Tokens,
    clicked_station: &mut Option<StationProfile>,
    sync_frame: &mut Option<usize>,
) {
    let max_lr_pts = fad
        .trajectory
        .iter()
        .chain(&fad.active_stations)
        .map(|p| p.l_r)
        .chain(state.pinned_fad.iter().flat_map(|p| p.trajectory.iter().map(|(lr, _)| *lr).chain(p.active_point.map(|(lr, _)| lr))))
        .filter(|x| x.is_finite())
        .fold(fad.effective_lr_max, f64::max);
    let max_kr_pts = fad
        .trajectory
        .iter()
        .chain(&fad.active_stations)
        .map(|p| p.k_r)
        .chain(state.pinned_fad.iter().flat_map(|p| p.trajectory.iter().map(|(_, kr)| *kr).chain(p.active_point.map(|(_, kr)| kr))))
        .filter(|x| x.is_finite())
        .fold(1.0_f64, f64::max);

    let x_max = (max_lr_pts * 1.1).max(1.2);
    let y_max = (max_kr_pts * 1.1).max(1.15);

    let plot_h = if chart_height.is_finite() { chart_height.clamp(FAD_HEIGHT, FAD_MAX_HEIGHT) } else { FAD_HEIGHT };
    let (outer, response) = ui.allocate_exact_size(vec2(ui.available_width().max(140.0), plot_h + AXIS_BOTTOM), egui::Sense::click());
    let rect = Rect::from_min_max(outer.min + vec2(AXIS_LEFT, AXIS_TOP), outer.max - vec2(AXIS_RIGHT, AXIS_BOTTOM));
    let painter = ui.painter_at(outer);
    painter.rect_filled(rect, 3.0, t.field);
    painter.rect_stroke(rect, 3.0, Stroke::new(1.0, t.border), egui::StrokeKind::Inside);

    let map = |lr: f64, kr: f64| -> Pos2 {
        let tx = (lr / x_max).clamp(0.0, 1.0) as f32;
        let ty = (kr / y_max).clamp(0.0, 1.0) as f32;
        pos2(rect.left() + tx * rect.width(), rect.bottom() - ty * rect.height())
    };

    crate::ffs_charts::draw_fad_grid(&painter, rect, x_max, y_max, &map, t);

    // Safe area shading via triangle-strip Mesh (accurate for non-convex Option 1/2 curves).
    if fad.envelope.len() >= 2 {
        let mut mesh = egui::epaint::Mesh::default();
        let safe_fill = t.ok.gamma_multiply(0.12);
        for pair in fad.envelope.windows(2) {
            let (Some(&[x0, y0]), Some(&[x1, y1])) = (pair.first(), pair.get(1)) else { continue };
            if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite()) {
                continue;
            }
            let b0 = map(x0, 0.0);
            let t0 = map(x0, y0);
            let t1 = map(x1, y1);
            let b1 = map(x1, 0.0);
            let base = mesh.vertices.len() as u32;
            for pt in [b0, t0, t1, b1] {
                mesh.vertices.push(egui::epaint::Vertex { pos: pt, uv: egui::epaint::WHITE_UV, color: safe_fill });
            }
            mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        if !mesh.is_empty() {
            painter.add(egui::Shape::mesh(mesh));
        }
        let env_pts: Vec<Pos2> = fad.envelope.iter().filter(|[x, y]| x.is_finite() && y.is_finite()).map(|&[x, y]| map(x, y)).collect();
        if env_pts.len() >= 2 {
            painter.add(egui::Shape::line(env_pts, Stroke::new(2.0, t.ok)));
        }
    }

    // L_r,max,eff vertical cutoff line.
    let lr_cut_x = map(fad.effective_lr_max, 0.0).x;
    painter.line_segment([pos2(lr_cut_x, rect.top()), pos2(lr_cut_x, rect.bottom())], Stroke::new(1.0, t.warm));

    // Radial assessment ray for the active verdict.
    if let Some(verdict) = &fad.active_verdict
        && let Some([ix, iy]) = verdict.intersection
    {
        painter.line_segment([map(0.0, 0.0), map(ix, iy)], Stroke::new(1.0, t.text_dim));
        painter.circle_filled(map(ix, iy), 2.5, t.text_dim);
    }

    // Pinned ghost overlay behind the live FAD curve.
    if let Some(pinned) = &state.pinned_fad {
        crate::ffs_charts::draw_pinned_fad_overlay(&painter, pinned, &map, t);
    }

    // Trajectory polyline + increment dots.
    let traj_pts: Vec<(&FadPoint, Pos2)> =
        fad.trajectory.iter().filter(|pt| pt.l_r.is_finite() && pt.k_r.is_finite()).map(|pt| (pt, map(pt.l_r, pt.k_r))).collect();
    if traj_pts.len() >= 2 {
        painter.add(egui::Shape::line(traj_pts.iter().map(|(_, p)| *p).collect(), Stroke::new(1.5, t.accent)));
    }

    let is_active_pt = |pt: &FadPoint| -> bool {
        match report.active_frame {
            Some(f) => pt.frame_index == Some(f),
            None => pt.step_number == report.active_warp_step,
        }
    };

    for &(pt, pos) in &traj_pts {
        let active = is_active_pt(pt);
        let fill = if pt.acceptable { t.accent } else { t.error };
        painter.circle(pos, if active { 5.0 } else { 3.5 }, fill, Stroke::new(1.0, t.overlay_text));
        if active {
            painter.circle_stroke(pos, 7.0, Stroke::new(2.0, t.pick_selected));
        }
    }

    // Active-increment station cloud.
    let station_pts: Vec<(&FadPoint, Pos2)> =
        fad.active_stations.iter().filter(|pt| pt.l_r.is_finite() && pt.k_r.is_finite()).map(|pt| (pt, map(pt.l_r, pt.k_r))).collect();
    for &(pt, pos) in &station_pts {
        let fill = if pt.acceptable { t.ok } else { t.error };
        let selected = state.selected_domain.as_deref() == Some(pt.domain_id.as_str());
        painter.circle(pos, if selected { 4.2 } else { 3.0 }, fill, Stroke::new(1.0, t.overlay_text));
        if selected {
            painter.circle_stroke(pos, 6.2, Stroke::new(1.8, t.pick_selected));
        }
    }

    // Hover tooltip on trajectory or active-station dots.
    if let Some(ptr) = response.hover_pos().filter(|p| rect.contains(*p)) {
        let best_traj = traj_pts
            .iter()
            .filter_map(|&(pt, pos)| {
                let d = ptr.distance(pos);
                (d <= HIT_RADIUS_PX).then_some((pt, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1));
        let best_st = station_pts
            .iter()
            .filter_map(|&(pt, pos)| {
                let d = ptr.distance(pos);
                (d <= HIT_RADIUS_PX).then_some((pt, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1));
        let nearest = match (best_traj, best_st) {
            (Some((a, da)), Some((b, db))) => Some(if da <= db { a } else { b }),
            (Some((a, _)), None) => Some(a),
            (None, Some((b, _))) => Some(b),
            (None, None) => None,
        };
        if let Some(pt) = nearest {
            let rf = pt.reserve_factor.map_or_else(|| "—".to_string(), number);
            let margin = pt.safety_margin.map_or_else(|| "—".to_string(), number);
            let tip = format!(
                "Inc {} (λ = {}) · {}\nL_r = {} · K_r = {} (allow {})\nRF = {rf} · Margin = {margin} · {}",
                pt.increment,
                number(pt.load_factor),
                pt.domain_id,
                number(pt.l_r),
                number(pt.k_r),
                number(pt.k_r_allow),
                limiting_mode_label(pt.limiting_mode)
            );
            response.clone().on_hover_text(tip);
        }
    }

    // Click: sync nonlinear increment if clicking a trajectory dot with frame_index, else select station.
    if response.clicked()
        && let Some(ptr) = response.interact_pointer_pos()
    {
        let hit_traj = traj_pts
            .iter()
            .filter_map(|&(pt, pos)| {
                let d = ptr.distance(pos);
                (d <= HIT_RADIUS_PX).then_some((pt, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(pt, _)| pt);
        let hit_st = station_pts
            .iter()
            .filter_map(|&(pt, pos)| {
                let d = ptr.distance(pos);
                (d <= HIT_RADIUS_PX).then_some((pt, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(pt, _)| pt);

        if let Some(pt) = hit_traj
            && let Some(frame) = pt.frame_index
            && hit_st.is_none_or(|st| ptr.distance(map(pt.l_r, pt.k_r)) <= ptr.distance(map(st.l_r, st.k_r)))
        {
            *sync_frame = Some(frame);
        } else if let Some(st) = hit_st {
            state.selected_domain = Some(st.domain_id.clone());
            if let Some(prof) = report.active_profiles.iter().find(|p| p.domain_id == st.domain_id) {
                *clicked_station = Some(prof.clone());
            }
        }
    }

    // Secondary verdict detail strip below the FAD chart (headline verdict lives in top header).
    if let Some(v) = &fad.active_verdict {
        let k_eff = v.k_eff.map_or_else(|| "—".to_string(), |k| with_unit(number(k), Some(k_unit)));
        ui.label(
            RichText::new(format!("K_eff = {k_eff} · K_r,allow = {} · {}", number(v.k_r_allow), limiting_mode_label(v.limiting_mode)))
                .small()
                .monospace()
                .color(t.text_dim),
        );
        if v.epfm_k_j_ratio.is_some() || v.epfm_j_ratio.is_some() {
            let kj_r = v.epfm_k_j_ratio.map_or_else(|| "—".to_string(), number);
            let j_r = v.epfm_j_ratio.map_or_else(|| "—".to_string(), number);
            ui.label(RichText::new(format!("Separate EPFM ratios: K_J / K_mat = {kj_r} · J / J_mat = {j_r}")).small().color(t.text_dim));
        }
        if v.assessment_temp_k.is_some() || v.k_mat.is_some() || v.sigma_ys.is_some() {
            let t_unit = units.symbol(Quantity::Temperature);
            let p_unit = units.symbol(Quantity::Pressure);
            let (k_scale, _) = k_scale_and_unit(units);
            let t_str = v
                .assessment_temp_k
                .and_then(|tk| units.express(Quantity::Temperature, tk).ok())
                .map_or_else(|| "—".to_string(), |tv| with_unit(number(tv), Some(t_unit)));
            let km_str =
                v.k_mat.map(|km| km * k_scale).filter(|x| x.is_finite()).map_or_else(|| "—".to_string(), |km| with_unit(number(km), Some(k_unit)));
            let ys_str = v
                .sigma_ys
                .and_then(|ys| units.express(Quantity::Pressure, ys).ok())
                .map_or_else(|| "—".to_string(), |ys| with_unit(number(ys), Some(p_unit)));
            let resp = ui.label(RichText::new(format!("T_assess = {t_str} · K_mat = {km_str} · σ_ys = {ys_str}")).small().color(t.text_dim));
            if let Some(tk) = v.assessment_temp_k {
                resp.on_hover_text(format!("Assessment temperature: {tk:.2} K"));
            }
        }
    }
}

fn validated_text_edit(ui: &mut egui::Ui, hint: &str, buf: &mut String, width: f32, err: Option<&str>, t: &Tokens) -> bool {
    let Some(msg) = err else {
        return ui.add(egui::TextEdit::singleline(buf).hint_text(hint).desired_width(width)).changed();
    };
    ui.vertical(|ui| {
        let changed = ui
            .scope(|ui| {
                let s = Stroke::new(1.0, t.error);
                ui.visuals_mut().widgets.inactive.bg_stroke = s;
                ui.visuals_mut().widgets.hovered.bg_stroke = s;
                ui.visuals_mut().widgets.active.bg_stroke = s;
                ui.add(egui::TextEdit::singleline(buf).hint_text(hint).desired_width(width))
            })
            .inner
            .on_hover_text(msg)
            .changed();
        ui.label(RichText::new(msg).small().color(t.error));
        changed
    })
    .inner
}

#[allow(clippy::too_many_arguments)]
fn plain_num_input(
    ui: &mut egui::Ui,
    hint: &str,
    buf: &mut String,
    out: &mut Option<f64>,
    width: f32,
    rule: NumRule,
    extra_err: Option<&str>,
    t: &Tokens,
) {
    let err = validate_buf(buf, rule).or(extra_err);
    if validated_text_edit(ui, hint, buf, width, err, t) {
        *out = parse_input_f64(buf);
    }
}

#[allow(clippy::too_many_arguments)]
fn qty_input(
    ui: &mut egui::Ui,
    q: Quantity,
    units: &DisplaySystem,
    hint: &str,
    buf: &mut String,
    out_si: &mut Option<f64>,
    width: f32,
    rule: NumRule,
    extra_err: Option<&str>,
    t: &Tokens,
) {
    let err = validate_buf(buf, rule).or(extra_err);
    if validated_text_edit(ui, hint, buf, width, err, t) {
        *out_si = parse_input_f64(buf).and_then(|v| units.to_si(q, v).ok()).filter(|v| v.is_finite());
    }
}

#[allow(clippy::too_many_arguments)]
fn k_input(ui: &mut egui::Ui, k_scale: f64, k_unit: &str, buf: &mut String, out_si: &mut Option<f64>, width: f32, rule: NumRule, t: &Tokens) {
    let err = validate_buf(buf, rule);
    if validated_text_edit(ui, k_unit, buf, width, err, t) {
        *out_si = parse_input_f64(buf).filter(|_| k_scale.is_finite() && k_scale > 0.0).map(|v| v / k_scale);
    }
}

/// 3D viewport crack-front overlay drawn strictly through `plot.node_position(node)` so
/// deformed frames and `view.hide` hidden bodies are always respected.
pub fn overlay(app: &mut ModelApp, painter: &egui::Painter, rect: Rect, t: &Tokens) {
    if !app.ui.show_ffs && !app.ui.show_fad {
        return;
    }
    let Some(plot) = app.plot() else { return };
    let Some(state) = app.ffs.as_ref() else { return };
    let Some(report) = state.report_for(&plot.view.step) else { return };

    let mut by_step: BTreeMap<usize, Vec<&StationProfile>> = BTreeMap::new();
    for p in &report.active_profiles {
        by_step.entry(p.increment).or_default().push(p);
    }

    for (_, stations) in by_step {
        let mut prev: Option<Pos2> = None;
        for prof in stations {
            let screen =
                prof.focus_node.and_then(|n| plot.node_position(n)).and_then(|w| crate::viewport::to_screen(app, w)).filter(|p| rect.contains(*p));
            let Some(at) = screen else {
                // Break polyline across hidden or offscreen nodes so no line bridges gaps.
                prev = None;
                continue;
            };
            if let Some(before) = prev {
                painter.line_segment([before, at], Stroke::new(2.0, t.accent));
            }
            prev = Some(at);

            let col = spread_color(prof.spread_status, t);
            let is_selected = state.selected_domain.as_deref() == Some(prof.domain_id.as_str());
            let is_hovered = state.hovered_domain.as_deref() == Some(prof.domain_id.as_str());
            painter.circle(at, 3.5, col, Stroke::new(1.0, t.overlay_text));
            if is_hovered {
                painter.circle_stroke(at, 5.5, Stroke::new(1.5, t.pick_hover));
            }
            if is_selected {
                painter.circle_stroke(at, 6.5, Stroke::new(2.0, t.pick_selected));
                let galley = painter.layout_no_wrap(prof.domain_id.clone(), FontId::proportional(11.0), t.overlay_text);
                let label_rect = Rect::from_min_size(at + vec2(10.0, -galley.size().y * 0.5 - 3.0), galley.size() + vec2(10.0, 6.0));
                painter.rect_filled(label_rect, 3.0, t.overlay);
                painter.galley(label_rect.left_top() + vec2(5.0, 3.0), galley, t.overlay_text);
            }
        }
    }
}

/// Format active station count for summary strips.
#[allow(dead_code)]
fn _station_count(n: usize) -> String {
    count(n as u64)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use fieldcraft_engine::Session;
    use fieldcraft_model::units::Preset;
    use serde_json::json;

    use super::*;

    fn scratch_dir(tag: &str) -> std::path::PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("fieldcraft-ui-ffs-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn collect_texts(shapes: &[egui::epaint::ClippedShape], out: &mut Vec<String>) {
        fn walk(s: &egui::Shape, out: &mut Vec<String>) {
            match s {
                egui::Shape::Text(t) => out.push(t.galley.text().to_string()),
                egui::Shape::Vec(v) => {
                    for child in v {
                        walk(child, out);
                    }
                }
                _ => {}
            }
        }
        for cs in shapes {
            walk(&cs.shape, out);
        }
    }

    fn collect_circles(shapes: &[egui::epaint::ClippedShape], out: &mut Vec<(Pos2, f32, Color32)>) {
        fn walk(s: &egui::Shape, out: &mut Vec<(Pos2, f32, Color32)>) {
            match s {
                egui::Shape::Circle(c) => out.push((c.center, c.radius, c.fill)),
                egui::Shape::Vec(v) => {
                    for child in v {
                        walk(child, out);
                    }
                }
                _ => {}
            }
        }
        for cs in shapes {
            walk(&cs.shape, out);
        }
    }

    fn find_button_center(shapes: &[egui::epaint::ClippedShape], label: &str) -> Option<Pos2> {
        fn walk(s: &egui::Shape, label: &str) -> Option<Pos2> {
            match s {
                egui::Shape::Text(t) if t.galley.text() == label => Some(t.pos + t.galley.size() * 0.5),
                egui::Shape::Vec(v) => v.iter().find_map(|c| walk(c, label)),
                _ => None,
            }
        }
        shapes.iter().find_map(|cs| walk(&cs.shape, label))
    }

    fn build_fracture_app() -> (ModelApp, u32, u32) {
        use fieldcraft_geometry::sample::{Plate, plate_design};
        let dir = scratch_dir("session");
        let plate_path = dir.join("plate.solidcraft");
        std::fs::write(&plate_path, plate_design(&Plate::default()).unwrap()).unwrap();
        let mut s = Session::default();
        s.execute("geometry.open", &json!({"path": plate_path.to_str().unwrap()})).unwrap();
        s.run_script(&json!([
            {"command": "model.units", "params": {"system": "mm-t-s-N-MPa"}},
            {"command": "mesh.block", "params": {"body": "Body1", "kind": "hex8", "corners": [[0, 0, 0], [20, 0, 0], [20, 10, 0], [0, 10, 0], [0, 0, 10], [20, 0, 10], [20, 10, 10], [0, 10, 10]], "divisions": [2, 1, 1]}}
        ]))
        .unwrap();

        let mut clamp = Vec::new();
        let mut tip = Vec::new();
        let mut front = Vec::new();
        for (&label, n) in s.model.nodes() {
            if n.xyz[0].abs() < 1e-6 {
                clamp.push(label);
            } else if (n.xyz[0] - 0.02).abs() < 1e-6 {
                tip.push(label);
            } else if (n.xyz[0] - 0.01).abs() < 1e-6 && n.xyz[2].abs() < 1e-6 {
                front.push((n.xyz[1], label));
            }
        }
        front.sort_by(|a, b| a.0.total_cmp(&b.0));
        let n_a = front[0].1;
        let n_b = front[1].1;

        s.run_script(&json!([
            {"command": "model.set.create", "params": {"name": "all", "elements": [1, 2]}},
            {"command": "model.set.create", "params": {"name": "fix", "nodes": clamp}},
            {"command": "model.set.create", "params": {"name": "pull_face", "nodes": tip}},
            {"command": "model.set.create", "params": {"name": "front", "nodes": [n_a, n_b]}},
            {"command": "model.material.create", "params": {"name": "Steel", "elastic": {"type": "isotropic", "young": 210000, "poisson": 0.3}}},
            {"command": "model.material.plasticity", "params": {"name": "Steel", "plastic": {"type": "bilinear", "yield_stress": 400.0, "hardening_modulus": 2000.0, "hardening": "isotropic"}}},
            {"command": "model.section.create", "params": {"name": "solid", "set": "all", "material": "Steel", "kind": {"type": "solid"}}},
            {"command": "model.boundary_condition.create", "params": {"name": "clamp", "type": "fixed", "target": {"set": "fix"}}},
            {"command": "model.load.create", "params": {"name": "pull", "type": "force", "target": {"set": "pull_face"}, "vector": [20000, 0, 0]}},
            {"command": "model.step.create", "params": {"name": "Pull", "procedure": {"type": "nonlinear_static", "nonlinear_geometry": false, "max_increments": 2}, "boundary_conditions": ["clamp"], "loads": ["pull"]}},
            {"command": "model.step.create", "params": {"name": "Other", "procedure": {"type": "static"}, "boundary_conditions": ["clamp"], "loads": ["pull"]}}
        ]))
        .unwrap();

        let n_count = s.model.nodes().len();
        let e_count = s.model.elements().len();
        std::fs::write(dir.join("model.inp"), "! fieldcraft-units: mm-t-s-N-MPa\n").unwrap();
        let row26 = vec!["0.0"; 26].join(" ");
        for (tag, u_tip, rx) in [("0000001", 0.2, -2500.0), ("0000002", 0.8, -5000.0)] {
            let wnd = (1..=n_count)
                .map(|lbl| if tip.contains(&(lbl as u32)) { format!("{u_tip} 0.0 0.0") } else { "0.0 0.0 0.0".into() })
                .collect::<Vec<_>>()
                .join("\n");
            let wnr = (1..=n_count)
                .map(|lbl| if clamp.contains(&(lbl as u32)) { format!("{rx} 0.0 0.0") } else { "0.0 0.0 0.0".into() })
                .collect::<Vec<_>>()
                .join("\n");
            std::fs::write(dir.join(format!("wnd{tag}_text")), format!("#\n{wnd}\n")).unwrap();
            std::fs::write(dir.join(format!("wnr{tag}_text")), format!("#\n{wnr}\n")).unwrap();
            std::fs::write(dir.join(format!("wns{tag}_text")), format!("#\n{}", vec![row26.as_str(); n_count].join("\n"))).unwrap();
            std::fs::write(dir.join(format!("wes{tag}_text")), format!("#\n{}", vec![row26.as_str(); e_count].join("\n"))).unwrap();
        }

        let domain_block = |id: &str, step: usize, node: u32, j_base: f64, k_base: f64| -> String {
            let (j1, j2, j3) = (j_base * 0.85, j_base, j_base * 1.02);
            let (k1, k2, k3) = (k_base * 0.85, k_base, k_base * 1.02);
            format!(
                "\
 loading: pull  step: {step}
     Domain definition:  {id}

        Number of front nodes:    1 Nodes on front:
              {node}
        Direction cosines:   0.000000  1.000000  0.000000
        Tangent vector direction cosines:   0.000000  0.000000  1.000000
        Front order:  1     Verify front: T Domain type:  4
     ** end of domain definition **

                         domain-integral post-processing
                         -------------------------------
 step:     {step}
 domain id: {id}
 area under q along front:        2.500000E+01

                                             J-integral components
                                          ===========================
 domain        dm1          dm2          dm3          dm4          dm5          dm6          dm7          dm8       total J   killed ele
     1     {j1:.4E}   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {j1:.4E}   (  0)
     2     {j2:.4E}   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {j2:.4E}   (  0)
     3     {j3:.4E}   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {j3:.4E}   (  0)

    average:  {j2:.4E}   minimum:  {j1:.4E}   maximum: {j3:.4E}     ({id})

               Static I-values
                          -- KI = 1, KII = 0, KIII = 0, plane strain --
 domain        II1          II2          II3          II4          II5          II6          II7          II8       total I     KI (pstrn) killed ele
     1     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {k1:.4E}   (  0)
     2     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {k2:.4E}   (  0)
     3     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {k3:.4E}   (  0)
    average:  {k2:.4E}   minimum:  {k1:.4E}   maximum: {k3:.4E}     ({id})
"
            )
        };
        let stdout = [
            domain_block("cf_0001", 1, n_a, 5.0, 250.0),
            domain_block("cf_0002", 1, n_b, 8.0, 320.0),
            domain_block("cf_0001", 2, n_a, 15.0, 450.0),
            domain_block("cf_0002", 2, n_b, 24.0, 580.0),
        ]
        .join("\n");
        std::fs::write(dir.join("warp3d.out"), stdout).unwrap();

        s.execute("solve.static", &json!({"step": "Other"})).unwrap();
        s.execute("results.read", &json!({"format": "warp3d", "step": "Pull", "path": dir.to_string_lossy()})).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        let mut app = ModelApp::new(s);
        app.run("results.deformed", json!({"step": "Pull", "show": true, "scale": 10.0})).unwrap();
        (app, n_a, n_b)
    }

    fn run_app_ui(app: &mut ModelApp, ctx: &egui::Context, w: f32, h: f32, time: f64, events: Vec<egui::Event>) -> egui::FullOutput {
        let mut out = ctx.run_ui(
            egui::RawInput { time: Some(time), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(w, h))), events, ..Default::default() },
            |ui| {
                app.logic(ui.ctx());
                app.ui(ui);
            },
        );
        out.textures_delta.clear();
        out
    }

    #[test]
    fn responsive_layout_and_si_preservation_across_all_unit_presets() {
        let (mut app, _, _) = build_fracture_app();
        app.open_ffs();
        app.open_fad();
        {
            let ffs = app.ffs.as_mut().unwrap();
            ffs.fad_option = FadOption::Option2;
            ffs.sigma_ref_full_si = Some(220.0e6);
            ffs.k_mat_si = Some(80.0e6);
        }

        let ctx = egui::Context::default();
        for (i, (w, h)) in [(1280.0, 800.0), (640.0, 480.0)].into_iter().enumerate() {
            let _warm = run_app_ui(&mut app, &ctx, w, h, (i * 2 + 1) as f64, Vec::new());
            let out = run_app_ui(&mut app, &ctx, w, h, (i * 2 + 2) as f64, Vec::new());
            let vp = app.viewport.rect.expect("CentralPanel viewport rect");
            assert!(vp.height() > 50.0, "CentralPanel must not be starved at {w}x{h}: {vp:?}");
            assert!(app.layout.contains_key("ffs"), "dockable ffs panel recorded in app.layout");
            assert!(app.layout.contains_key("fad"), "dockable fad panel recorded in app.layout");
            let mut texts = Vec::new();
            collect_texts(&out.shapes, &mut texts);
            assert!(texts.iter().any(|t| t.contains("FFS Assessment")), "ffs={:?} {texts:?}", app.layout.get("ffs"));
            assert!(texts.iter().any(|t| t.contains("API 579-1 Option 1 / 2 / 3 FAD")), "{texts:?}");
            if w >= 1280.0 {
                assert!(texts.iter().any(|t| t.contains("J-integral along crack front")), "{texts:?}");
            }
            assert!(
                app.ffs.as_ref().and_then(|f| f.report_for("Pull")).and_then(|r| r.fad.as_ref()).and_then(|f| f.active_verdict.as_ref()).is_some(),
                "FAD verdict evaluated cleanly at {w}x{h}"
            );
        }

        // Switching across every Preset::ALL preserves SI inputs and updates display units cleanly.
        for (i, preset) in Preset::ALL.into_iter().enumerate() {
            app.run("model.units", json!({"system": preset.label()})).unwrap();
            let mut out = ctx.run_ui(
                egui::RawInput {
                    time: Some((10 + i) as f64),
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1000.0, 600.0))),
                    ..Default::default()
                },
                |ui| fad_body(&mut app, ui, &Tokens::dark()),
            );
            out.textures_delta.clear();
            let mut texts = Vec::new();
            collect_texts(&out.shapes, &mut texts);
            assert!(texts.iter().any(|t| t.contains("ACCEPTABLE") || t.contains("UNACCEPTABLE")), "{texts:?}");
            let ffs = app.ffs.as_ref().unwrap();
            assert!((ffs.sigma_ref_full_si.unwrap() - 220.0e6).abs() < 1e-6);
            assert!((ffs.k_mat_si.unwrap() - 80.0e6).abs() < 1e-6);
            let report = ffs.report_for("Pull").unwrap();
            assert!(report.fad.as_ref().and_then(|f| f.active_verdict.as_ref()).is_some());
            assert!(ffs.last_error.is_none());
        }
    }

    #[test]
    fn station_click_to_focus_probing_and_view_hide_overlay() {
        let (mut app, n_a, n_b) = build_fracture_app();
        app.open_ffs();
        let ctx = egui::Context::default();
        let t = Tokens::dark();

        // Render ffs_body once to populate cached_report and screen dots for cf_0001 / cf_0002.
        let plot = app.plot().unwrap();
        let mut out = ctx.run_ui(
            egui::RawInput { time: Some(1.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800.0, 420.0))), ..Default::default() },
            |ui| ffs_body(&mut app, ui, &t),
        );
        out.textures_delta.clear();

        let mut circles = Vec::new();
        collect_circles(&out.shapes, &mut circles);
        // Two station dots drawn on the crack-front profile plot (rightmost = cf_0002 at node n_b).
        let mut station_dots: Vec<Pos2> =
            circles.iter().filter(|(_, r, _)| (*r - 3.5).abs() < 0.2 || (*r - 4.5).abs() < 0.2).map(|(c, _, _)| *c).collect();
        station_dots.sort_by(|a, b| a.x.total_cmp(&b.x));
        let second_dot = *station_dots.last().expect("second station dot");

        let click = vec![
            egui::Event::PointerMoved(second_dot),
            egui::Event::PointerButton { pos: second_dot, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() },
            egui::Event::PointerButton { pos: second_dot, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() },
        ];
        let mut click_out = ctx.run_ui(
            egui::RawInput {
                time: Some(2.0),
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800.0, 420.0))),
                events: click,
                ..Default::default()
            },
            |ui| ffs_body(&mut app, ui, &t),
        );
        click_out.textures_delta.clear();

        assert_eq!(app.ffs.as_ref().and_then(|f| f.selected_domain.as_deref()), Some("cf_0002"));
        let expected_b = plot.node_position(n_b).unwrap();
        assert!(app.cam.target.dist(expected_b) < 1e-12, "camera focused on cf_0002 node {n_b}");
        assert_eq!(app.probe.as_ref().map(|p| p.node), Some(n_b), "final state probes focus_node");

        // Intermediate increment: click moves camera to deformed position WITHOUT probing final state.
        app.run("results.frame", json!({"step": "Pull", "frame": 1})).unwrap();
        app.probe = None;
        let plot_mid = app.plot().unwrap();
        let mut mid_out = ctx.run_ui(
            egui::RawInput { time: Some(3.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800.0, 420.0))), ..Default::default() },
            |ui| ffs_body(&mut app, ui, &t),
        );
        mid_out.textures_delta.clear();
        let mut mid_circles = Vec::new();
        collect_circles(&mid_out.shapes, &mut mid_circles);
        let mut mid_dots: Vec<Pos2> =
            mid_circles.iter().filter(|(_, r, _)| (*r - 3.5).abs() < 0.2 || (*r - 4.5).abs() < 0.2).map(|(c, _, _)| *c).collect();
        mid_dots.sort_by(|a, b| a.x.total_cmp(&b.x));
        let first_dot = *mid_dots.first().expect("first station dot");
        let mid_click = vec![
            egui::Event::PointerMoved(first_dot),
            egui::Event::PointerButton { pos: first_dot, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() },
            egui::Event::PointerButton { pos: first_dot, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() },
        ];
        let mut mid_click_out = ctx.run_ui(
            egui::RawInput {
                time: Some(4.0),
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800.0, 420.0))),
                events: mid_click,
                ..Default::default()
            },
            |ui| ffs_body(&mut app, ui, &t),
        );
        mid_click_out.textures_delta.clear();
        assert_eq!(app.ffs.as_ref().and_then(|f| f.selected_domain.as_deref()), Some("cf_0001"));
        assert!(app.cam.target.dist(plot_mid.node_position(n_a).unwrap()) < 1e-12);
        assert!(app.probe.is_none(), "intermediate increment must not probe final-state nodal values");

        // 3D overlay draws stations when visible, and skips hidden body completely on view.hide.
        app.viewport.rect = Some(Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0)));
        app.fit_view();
        let mut vis_out = ctx.run_ui(
            egui::RawInput { time: Some(5.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0))), ..Default::default() },
            |ui| {
                overlay(
                    &mut app,
                    &ui.painter_at(Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0))),
                    Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0)),
                    &t,
                )
            },
        );
        vis_out.textures_delta.clear();
        let mut vis_circles = Vec::new();
        collect_circles(&vis_out.shapes, &mut vis_circles);
        assert!(vis_circles.len() >= 2, "overlay draws crack-front dots when body is visible");

        app.run("view.hide", json!({"items": [{"kind": "body", "name": "Body1"}]})).unwrap();
        let hidden_plot = app.plot().unwrap();
        assert!(hidden_plot.node_position(n_a).is_none());
        let saved_target = app.cam.target;
        let prof_a = app.ffs.as_ref().unwrap().report_for("Pull").unwrap().active_profiles[0].clone();
        focus_station(&mut app, &hidden_plot, &prof_a);
        assert_eq!(app.cam.target, saved_target, "click-to-focus must skip hidden body instead of falling back to model.node");

        let mut hid_out = ctx.run_ui(
            egui::RawInput { time: Some(6.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0))), ..Default::default() },
            |ui| {
                overlay(
                    &mut app,
                    &ui.painter_at(Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0))),
                    Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0)),
                    &t,
                )
            },
        );
        hid_out.textures_delta.clear();
        let mut hid_circles = Vec::new();
        collect_circles(&hid_out.shapes, &mut hid_circles);
        assert!(hid_circles.is_empty(), "overlay must emit zero circles for hidden body");
    }

    #[test]
    fn bidirectional_fad_increment_sync_shared_spread_and_file_flows() {
        let (mut app, _, _) = build_fracture_app();
        let ctx = egui::Context::default();
        let t = Tokens::dark();

        // Results > Fracture Integrals uses Ring-1-excluded Auto spread (2.0% Good), FFS Assessment… toggles ffs,
        // and FAD Curve… toggles fad independently.
        let mut rp_out = ctx.run_ui(
            egui::RawInput { time: Some(1.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(320.0, 800.0))), ..Default::default() },
            |ui| {
                crate::results_panel::body(&mut app, ui, &t);
            },
        );
        rp_out.textures_delta.clear();
        let mut rp_texts = Vec::new();
        collect_texts(&rp_out.shapes, &mut rp_texts);
        assert!(rp_texts.iter().any(|s| s.contains("2.0% (Good)")), "expected Ring-1-excluded spread in {rp_texts:?}");
        let ffs_btn = find_button_center(&rp_out.shapes, "FFS Assessment…").expect("FFS Assessment… button");
        let mut rp_click = ctx.run_ui(
            egui::RawInput {
                time: Some(2.0),
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(320.0, 800.0))),
                events: vec![
                    egui::Event::PointerMoved(ffs_btn),
                    egui::Event::PointerButton { pos: ffs_btn, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() },
                    egui::Event::PointerButton { pos: ffs_btn, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() },
                ],
                ..Default::default()
            },
            |ui| {
                crate::results_panel::body(&mut app, ui, &t);
            },
        );
        rp_click.textures_delta.clear();
        assert!(app.ui.show_ffs);
        assert!(!app.ui.show_fad);

        let fad_btn = find_button_center(&rp_out.shapes, "FAD Curve…").expect("FAD Curve… button");
        let mut fad_click = ctx.run_ui(
            egui::RawInput {
                time: Some(2.5),
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(320.0, 800.0))),
                events: vec![
                    egui::Event::PointerMoved(fad_btn),
                    egui::Event::PointerButton { pos: fad_btn, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() },
                    egui::Event::PointerButton { pos: fad_btn, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() },
                ],
                ..Default::default()
            },
            |ui| {
                crate::results_panel::body(&mut app, ui, &t);
            },
        );
        fad_click.textures_delta.clear();
        assert!(app.ui.show_fad);

        // Configure FAD and render wide fad_body so trajectory dots appear.
        {
            let ffs = app.ffs.as_mut().unwrap();
            ffs.fad_option = FadOption::Option2;
            ffs.sigma_ref_full_si = Some(220.0e6);
            ffs.k_mat_si = Some(80.0e6);
        }
        let mut out1 = ctx.run_ui(
            egui::RawInput { time: Some(3.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1000.0, 400.0))), ..Default::default() },
            |ui| fad_body(&mut app, ui, &t),
        );
        out1.textures_delta.clear();
        let mut circles = Vec::new();
        collect_circles(&out1.shapes, &mut circles);
        // Trajectory dots have radius 3.5 (non-active) and color t.accent (if acceptable) or t.error.
        // Increment 1 is non-active when viewing final frame (frame 2), so find the trajectory dot with radius ~3.5 and fill t.accent / t.error inside the right half.
        let inc1_dot = circles
            .iter()
            .filter(|(c, r, f)| c.x > 520.0 && (*r - 3.5).abs() < 0.2 && (*f == t.accent || *f == t.error))
            .map(|(c, _, _)| *c)
            .min_by(|a, b| a.x.total_cmp(&b.x))
            .expect("increment 1 trajectory dot");
        let mut out2 = ctx.run_ui(
            egui::RawInput {
                time: Some(4.0),
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1000.0, 400.0))),
                events: vec![
                    egui::Event::PointerMoved(inc1_dot),
                    egui::Event::PointerButton { pos: inc1_dot, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() },
                    egui::Event::PointerButton { pos: inc1_dot, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() },
                ],
                ..Default::default()
            },
            |ui| fad_body(&mut app, ui, &t),
        );
        out2.textures_delta.clear();
        assert_eq!(app.plot().unwrap().frame().map(|(k, ..)| k), Some(1), "clicking FAD inc-1 dot syncs results.frame");

        // Ribbon file_action("results.ffs") toggles show_ffs cleanly.
        assert!(app.file_action("results.ffs", &json!({}), false));
        assert!(!app.ui.show_ffs);
        assert!(app.file_action("results.ffs", &json!({}), false));
        assert!(app.ui.show_ffs);

        // export_csv_with("results.ffs") without save picker opens results.ffs form; with save picker writes CSV.
        app.export_csv_with("results.ffs", json!({"step": "Pull"}));
        assert_eq!(app.dialog.as_ref().map(|d| d.command), Some("results.ffs"));
        app.close_dialog();

        let dir = scratch_dir("export");
        let out_csv = dir.join("pull-ffs.csv");
        let out_str = out_csv.to_string_lossy().into_owned();
        app.services.pick_save = Some(Box::new(move |_, _| Some(out_str.clone())));
        app.export_csv_with("results.ffs", json!({"step": "Pull"}));
        assert!(!app.poll_picker());
        let csv_content = std::fs::read_to_string(&out_csv).unwrap();
        assert!(csv_content.contains("record_type,step,increment"), "{csv_content}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn control_channel_step_switching_lifecycle_and_one_line_replies() {
        let (mut app, _, _) = build_fracture_app();
        let ctx = egui::Context::default();
        let call = |app: &mut ModelApp, method: &str, params: Value| -> Value {
            let (tx, _rx) = std::sync::mpsc::channel();
            match crate::control::handle(app, &ctx, &crate::control::ControlRequest::new(method, params, tx)) {
                crate::control::Outcome::Done(v) => v,
                _ => json!({"ok": false}),
            }
        };

        // ui.set {show_ffs: true, show_fad: true} and ui.inspect report show_ffs, show_fad, layout.ffs, layout.fad, and ffs summary.
        assert_eq!(call(&mut app, "ui.set", json!({"show_ffs": true, "show_fad": true}))["ok"], true);
        assert!(app.ui.show_ffs && app.ui.show_fad);
        app.ffs.get_or_insert_with(Default::default).sigma_ref_full_si = Some(200.0e6);
        app.ffs.as_mut().unwrap().k_mat_si = Some(90.0e6);

        run_app_ui(&mut app, &ctx, 1280.0, 800.0, 1.0, Vec::new());
        let inspected = call(&mut app, "ui.inspect", json!({}));
        assert_eq!(inspected["result"]["ui"]["show_ffs"], true);
        assert_eq!(inspected["result"]["ui"]["show_fad"], true);
        assert!(inspected["result"]["layout"]["ffs"].is_array());
        assert!(inspected["result"]["layout"]["fad"].is_array());
        assert_eq!(inspected["result"]["ffs"]["open"], true);
        assert_eq!(inspected["result"]["ffs"]["fad_open"], true);
        assert_eq!(inspected["result"]["ffs"]["step"], "Pull");
        assert!(inspected["result"]["ffs"]["acceptable"].is_boolean());
        assert!(inspected["result"]["ffs"]["reserve_factor"].is_number());
        let panel_entries = inspected["result"]["panels"].as_array().unwrap();
        assert_eq!(panel_entries.iter().find(|p| p["id"] == "ffs").unwrap()["visible"], true);
        assert_eq!(panel_entries.iter().find(|p| p["id"] == "fad").unwrap()["visible"], true);

        // results.ffs never pops open app.reply when plot().is_some(), and replies read in <=200 chars on 1 line.
        assert!(app.reply.is_none());
        let ffs_val = app.run("results.ffs", json!({"step": "Pull"})).unwrap();
        assert!(app.reply.is_none(), "results.ffs must not pop open right-hand reply card when plot is active");
        let status = app.status.as_ref().unwrap().text.clone();
        assert!(!status.contains('\n') && status.chars().count() <= 200 && !status.contains("{\""));

        let s_line = crate::reply::summary_in("results.ffs", &ffs_val, app.session.units());
        assert!(!s_line.contains('\n') && s_line.chars().count() <= 200);
        let d_line = crate::reply::line("results.ffs", "Fitness-for-Service (FAD)", &json!({}), &ffs_val, app.session.units(), true);
        assert!(!d_line.contains('\n') && d_line.chars().count() <= 200);

        // Switching to a non-fracture step preserves FfsState inputs while showing the empty state.
        app.run("results.deformed", json!({"step": "Other"})).unwrap();
        let out_other = run_app_ui(&mut app, &ctx, 1280.0, 800.0, 2.0, Vec::new());
        let mut texts = Vec::new();
        collect_texts(&out_other.shapes, &mut texts);
        assert!(texts.iter().any(|s| s.contains("has no crack-front fracture results")), "{texts:?}");
        assert_eq!(app.ffs.as_ref().and_then(|f| f.k_mat_si), Some(90.0e6));

        // results.clear resets ffs, show_ffs, and show_fad.
        app.run("results.clear", json!({})).unwrap();
        assert!(!app.ui.show_ffs && !app.ui.show_fad && app.ffs.is_none());

        // file.new resets ffs, show_ffs, and show_fad via frame_new_document.
        app.ui.show_ffs = true;
        app.ui.show_fad = true;
        app.ffs = Some(FfsState::default());
        app.run("file.new", json!({})).unwrap();
        app.model_changed();
        assert!(!app.ui.show_ffs && !app.ui.show_fad && app.ffs.is_none());
    }

    fn build_sparse_mixed_mode_fracture_app(ring_start: usize) -> (ModelApp, u32, u32) {
        use fieldcraft_geometry::sample::{Plate, plate_design};
        let dir = scratch_dir("sparse-mixed");
        let plate_path = dir.join("plate.solidcraft");
        std::fs::write(&plate_path, plate_design(&Plate::default()).unwrap()).unwrap();
        let mut s = Session::default();
        s.execute("geometry.open", &json!({"path": plate_path.to_str().unwrap()})).unwrap();
        s.run_script(&json!([
            {"command": "model.units", "params": {"system": "mm-t-s-N-MPa"}},
            {"command": "mesh.block", "params": {"body": "Body1", "kind": "hex8", "corners": [[0, 0, 0], [20, 0, 0], [20, 10, 0], [0, 10, 0], [0, 0, 10], [20, 0, 10], [20, 10, 10], [0, 10, 10]], "divisions": [2, 1, 1]}}
        ]))
        .unwrap();

        let mut clamp = Vec::new();
        let mut tip = Vec::new();
        let mut front = Vec::new();
        for (&label, n) in s.model.nodes() {
            if n.xyz[0].abs() < 1e-6 {
                clamp.push(label);
            } else if (n.xyz[0] - 0.02).abs() < 1e-6 {
                tip.push(label);
            } else if (n.xyz[0] - 0.01).abs() < 1e-6 && n.xyz[2].abs() < 1e-6 {
                front.push((n.xyz[1], label));
            }
        }
        front.sort_by(|a, b| a.0.total_cmp(&b.0));
        let n_a = front[0].1;
        let n_b = front[1].1;

        s.run_script(&json!([
            {"command": "model.set.create", "params": {"name": "all", "elements": [1, 2]}},
            {"command": "model.set.create", "params": {"name": "fix", "nodes": clamp}},
            {"command": "model.set.create", "params": {"name": "pull_face", "nodes": tip}},
            {"command": "model.set.create", "params": {"name": "front", "nodes": [n_a, n_b]}},
            {"command": "model.material.create", "params": {"name": "Steel", "elastic": {"type": "isotropic", "young": 210000, "poisson": 0.3}}},
            {"command": "model.section.create", "params": {"name": "solid", "set": "all", "material": "Steel", "kind": {"type": "solid"}}},
            {"command": "model.boundary_condition.create", "params": {"name": "clamp", "type": "fixed", "target": {"set": "fix"}}},
            {"command": "model.load.create", "params": {"name": "pull", "type": "force", "target": {"set": "pull_face"}, "vector": [20000, 0, 0]}},
            {"command": "model.step.create", "params": {"name": "Pull", "procedure": {"type": "nonlinear_static", "nonlinear_geometry": false, "max_increments": 3}, "boundary_conditions": ["clamp"], "loads": ["pull"]}}
        ]))
        .unwrap();

        let n_count = s.model.nodes().len();
        let e_count = s.model.elements().len();
        std::fs::write(dir.join("model.inp"), "! fieldcraft-units: mm-t-s-N-MPa\n").unwrap();
        let row26 = vec!["0.0"; 26].join(" ");
        for (tag, u_tip, rx) in [("0000001", 0.2, -2000.0), ("0000002", 0.5, -3500.0), ("0000003", 0.8, -5000.0)] {
            let wnd = (1..=n_count)
                .map(|lbl| if tip.contains(&(lbl as u32)) { format!("{u_tip} 0.0 0.0") } else { "0.0 0.0 0.0".into() })
                .collect::<Vec<_>>()
                .join("\n");
            let wnr = (1..=n_count)
                .map(|lbl| if clamp.contains(&(lbl as u32)) { format!("{rx} 0.0 0.0") } else { "0.0 0.0 0.0".into() })
                .collect::<Vec<_>>()
                .join("\n");
            std::fs::write(dir.join(format!("wnd{tag}_text")), format!("#\n{wnd}\n")).unwrap();
            std::fs::write(dir.join(format!("wnr{tag}_text")), format!("#\n{wnr}\n")).unwrap();
            std::fs::write(dir.join(format!("wns{tag}_text")), format!("#\n{}", vec![row26.as_str(); n_count].join("\n"))).unwrap();
            std::fs::write(dir.join(format!("wes{tag}_text")), format!("#\n{}", vec![row26.as_str(); e_count].join("\n"))).unwrap();
        }

        let r0 = ring_start;
        let r1 = ring_start + 1;
        let r2 = ring_start + 2;
        let r3 = ring_start + 3;
        let domain_block = |id: &str, step: usize, node: u32, j_base: f64, k_base: f64| -> String {
            let (j0, j1, j2, j3) = (j_base * 0.80, j_base, j_base * 1.01, j_base * 1.02);
            let (k0, k1, k2, k3) = (k_base * 0.80, k_base, k_base * 1.01, k_base * 1.02);
            format!(
                "\
 loading: pull  step: {step}
     Domain definition:  {id}

        Number of front nodes:    1 Nodes on front:
              {node}
        Direction cosines:   0.000000  1.000000  0.000000
        Tangent vector direction cosines:   0.000000  0.000000  1.000000
        Front order:  1     Verify front: T Domain type:  4
     ** end of domain definition **

                         domain-integral post-processing
                         -------------------------------
 step:     {step}
 domain id: {id}
 area under q along front:        2.500000E+01

                                             J-integral components
                                          ===========================
 domain        dm1          dm2          dm3          dm4          dm5          dm6          dm7          dm8       total J   killed ele
    {r0}     {j0:.4E}   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {j0:.4E}   (  0)
    {r1}     {j1:.4E}   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {j1:.4E}   (  0)
    {r2}     {j2:.4E}   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {j2:.4E}   (  0)
    {r3}     {j3:.4E}   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {j3:.4E}   (  0)

    average:  {j1:.4E}   minimum:  {j0:.4E}   maximum: {j3:.4E}     ({id})

               Static I-values
                          -- KI = 1, KII = 0, KIII = 0, plane strain --
 domain        II1          II2          II3          II4          II5          II6          II7          II8       total I     KI (pstrn) killed ele
    {r0}     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {k0:.4E}   (  0)
    {r1}     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {k1:.4E}   (  0)
    {r2}     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {k2:.4E}   (  0)
    {r3}     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {k3:.4E}   (  0)
    average:  {k1:.4E}   minimum:  {k0:.4E}   maximum: {k3:.4E}     ({id})
  {k1:.4E}  {k0:.4E}  {k3:.4E}

                          -- KI = 0, KII = 1, KIII = 0, plane strain --
 domain        II1          II2          II3          II4          II5          II6          II7          II8       total I     KII (pstrn) killed ele
    {r0}     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {:.4E}   (  0)
    {r1}     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {:.4E}   (  0)
    {r2}     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {:.4E}   (  0)
    {r3}     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {:.4E}   (  0)
    average:  {:.4E}   minimum:  {:.4E}   maximum: {:.4E}     ({id})
  {:.4E}  {:.4E}  {:.4E}

                          -- KI = 0, KII = 0, KIII = 1 --
 domain        II1          II2          II3          II4          II5          II6          II7          II8       total I     KIII        killed ele
    {r0}     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {:.4E}   (  0)
    {r1}     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {:.4E}   (  0)
    {r2}     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {:.4E}   (  0)
    {r3}     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {:.4E}   (  0)
    average:  {:.4E}   minimum:  {:.4E}   maximum: {:.4E}     ({id})
  {:.4E}  {:.4E}  {:.4E}

                          --T-stress (\"plane strain\" auxiliary fields)--
 domain        II1          II2          II3          II4          II5          II6          II7          II8       total I     T11 (pstrn)      T33     killed ele
    {r0}     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00  -1.2000E+01  -3.5000E+00   (  0)
    {r1}     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00  -1.4000E+01  -4.0000E+00   (  0)
    {r2}     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00  -1.4200E+01  -4.1000E+00   (  0)
    {r3}     0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00  -1.4400E+01  -4.2000E+00   (  0)
    average:     minimum:     maximum:     ({id})
 -1.4000E+01 -1.2000E+01 -1.4400E+01
 -4.0000E+00 -3.5000E+00 -4.2000E+00
",
                k0 * 0.2,
                k1 * 0.2,
                k2 * 0.2,
                k3 * 0.2,
                k1 * 0.2,
                k0 * 0.2,
                k3 * 0.2,
                k1 * 0.2,
                k0 * 0.2,
                k3 * 0.2,
                k0 * 0.1,
                k1 * 0.1,
                k2 * 0.1,
                k3 * 0.1,
                k1 * 0.1,
                k0 * 0.1,
                k3 * 0.1,
                k1 * 0.1,
                k0 * 0.1,
                k3 * 0.1,
            )
        };
        // Step 1 and Step 3 evaluated; Step 2 intentionally omitted (sparse increment schedule).
        let stdout = [
            domain_block("cf_0001", 1, n_a, 5.0, 250.0),
            domain_block("cf_0002", 1, n_b, 8.0, 320.0),
            domain_block("cf_0001", 3, n_a, 15.0, 450.0),
            domain_block("cf_0002", 3, n_b, 24.0, 580.0),
        ]
        .join("\n");
        std::fs::write(dir.join("warp3d.out"), stdout).unwrap();
        s.execute("results.read", &json!({"format": "warp3d", "step": "Pull", "path": dir.to_string_lossy()})).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        let mut app = ModelApp::new(s);
        app.run("results.deformed", json!({"step": "Pull", "show": true, "scale": 10.0})).unwrap();
        (app, n_a, n_b)
    }

    #[test]
    fn mixed_mode_tabs_ring_bounds_jump_banner_and_build_params() {
        let (mut app, _, _) = build_sparse_mixed_mode_fracture_app(1);
        app.open_ffs();
        let ctx = egui::Context::default();
        let t = Tokens::dark();

        // 1. Mixed-mode ProfileQuantity (K_II, K_III, T_33), Plane strain badge, and local-axis legend render cleanly.
        for q in [ProfileQuantity::Kii, ProfileQuantity::Kiii, ProfileQuantity::T33] {
            app.ffs.as_mut().unwrap().quantity = q;
            let mut out = ctx.run_ui(
                egui::RawInput { time: Some(1.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 420.0))), ..Default::default() },
                |ui| ffs_body(&mut app, ui, &t),
            );
            out.textures_delta.clear();
            let mut texts = Vec::new();
            collect_texts(&out.shapes, &mut texts);
            assert!(texts.iter().any(|s| s.contains(q.label())), "missing {} in {texts:?}", q.label());
            assert!(texts.iter().any(|s| s == "Plane strain"), "missing Plane strain badge in {texts:?}");
            assert!(texts.iter().any(|s| s.contains(LOCAL_AXIS_LEGEND)), "missing local axis legend in {texts:?}");
            assert!(texts.iter().any(|s| s == "Rings 1–4"), "missing Rings 1–4 label in {texts:?}");
        }

        // 2. Ring Convergence tab renders kept & excluded rings and inspect_json reports chart_tab.
        app.ffs.as_mut().unwrap().chart_tab = FfsChartTab::RingConvergence;
        let mut ring_out = ctx.run_ui(
            egui::RawInput { time: Some(2.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 420.0))), ..Default::default() },
            |ui| ffs_body(&mut app, ui, &t),
        );
        ring_out.textures_delta.clear();
        let mut ring_texts = Vec::new();
        collect_texts(&ring_out.shapes, &mut ring_texts);
        assert!(ring_texts.iter().any(|s| s.contains("Ring convergence")), "{ring_texts:?}");
        assert!(ring_texts.iter().any(|s| s.contains("● kept (3)") && s.contains("○ excluded (1)")), "{ring_texts:?}");
        assert_eq!(app.ffs.as_ref().unwrap().inspect_json(true, false)["chart_tab"], "ring_convergence");

        // 3. Load History tab renders across evaluated increments and clicking an earlier point syncs results.frame.
        {
            let ffs = app.ffs.as_mut().unwrap();
            ffs.chart_tab = FfsChartTab::LoadHistory;
            ffs.quantity = ProfileQuantity::Kii;
            ffs.selected_domain = Some("cf_0002".into());
        }
        let mut hist_out = ctx.run_ui(
            egui::RawInput { time: Some(3.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 420.0))), ..Default::default() },
            |ui| ffs_body(&mut app, ui, &t),
        );
        hist_out.textures_delta.clear();
        let mut hist_texts = Vec::new();
        collect_texts(&hist_out.shapes, &mut hist_texts);
        assert!(hist_texts.iter().any(|s| s.contains("2 evaluated increment(s)")), "{hist_texts:?}");
        let mut hist_circles = Vec::new();
        collect_circles(&hist_out.shapes, &mut hist_circles);
        // Step 1 point has radius 3.5 (inactive while frame 3 is active); leftmost is Step 1.
        let step1_dot = hist_circles
            .iter()
            .filter(|(_, r, _)| (*r - 3.5).abs() < 0.2)
            .map(|(c, _, _)| *c)
            .min_by(|a, b| a.x.total_cmp(&b.x))
            .expect("step 1 load history dot");
        let mut hist_click_out = ctx.run_ui(
            egui::RawInput {
                time: Some(4.0),
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 420.0))),
                events: vec![
                    egui::Event::PointerMoved(step1_dot),
                    egui::Event::PointerButton { pos: step1_dot, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() },
                    egui::Event::PointerButton {
                        pos: step1_dot,
                        button: egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: Default::default(),
                    },
                ],
                ..Default::default()
            },
            |ui| ffs_body(&mut app, ui, &t),
        );
        hist_click_out.textures_delta.clear();
        assert_eq!(app.plot().unwrap().frame().map(|(k, ..)| k), Some(1), "clicking Load History step 1 syncs results.frame");

        // 4. Scrubbing to unevaluated frame 2 preserves selected_domain, renders jump banner, and jumping returns to an evaluated frame.
        app.run("results.frame", json!({"step": "Pull", "frame": 2})).unwrap();
        let mut empty_out = ctx.run_ui(
            egui::RawInput { time: Some(5.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 420.0))), ..Default::default() },
            |ui| ffs_body(&mut app, ui, &t),
        );
        empty_out.textures_delta.clear();
        assert_eq!(app.ffs.as_ref().and_then(|f| f.selected_domain.as_deref()), Some("cf_0002"), "unevaluated frame preserves selected_domain");
        let mut empty_texts = Vec::new();
        collect_texts(&empty_out.shapes, &mut empty_texts);
        let jump_label = empty_texts.iter().find(|s| s.starts_with("Jump to Inc ")).cloned().expect("jump banner button");
        let jump_pos = find_button_center(&empty_out.shapes, &jump_label).expect("jump button center");
        let mut jump_out = ctx.run_ui(
            egui::RawInput {
                time: Some(6.0),
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 420.0))),
                events: vec![
                    egui::Event::PointerMoved(jump_pos),
                    egui::Event::PointerButton { pos: jump_pos, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() },
                    egui::Event::PointerButton { pos: jump_pos, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() },
                ],
                ..Default::default()
            },
            |ui| ffs_body(&mut app, ui, &t),
        );
        jump_out.textures_delta.clear();
        assert_ne!(app.plot().unwrap().frame().map(|(k, ..)| k), Some(2), "jump banner switches away from unevaluated frame 2");

        // 5. build_params omits top-level domain_id only when complete FAD already sets station_mode: domain_id.
        let plot = app.plot().unwrap();
        let mut st = FfsState { selected_domain: Some("cf_0002".into()), ..Default::default() };
        let (p_no_fad, _) = st.build_params("Pull", None, &plot.units, true);
        assert_eq!(p_no_fad["domain_id"], "cf_0002");

        st.fad_enabled = true;
        st.station_mode = StationModeChoice::SelectedStation;
        st.sigma_ref_full_si = Some(200.0e6);
        st.k_mat_si = Some(80.0e6);
        let (p_fad_sel, inc) = st.build_params("Pull", None, &plot.units, true);
        assert!(!inc);
        assert!(p_fad_sel.get("domain_id").is_none(), "must omit top-level domain_id when fad sets station_mode=domain_id");
        assert_eq!(p_fad_sel["fad"]["station_mode"], "domain_id");
        assert_eq!(p_fad_sel["fad"]["domain_id"], "cf_0002");

        // 6. When ring_start > 1 (rings 5..=8), Exclude Ring 1 is disabled and Rings 5–8 is displayed.
        let (mut app_outer, _, _) = build_sparse_mixed_mode_fracture_app(5);
        app_outer.open_ffs();
        let mut outer_out = ctx.run_ui(
            egui::RawInput { time: Some(7.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 420.0))), ..Default::default() },
            |ui| ffs_body(&mut app_outer, ui, &t),
        );
        outer_out.textures_delta.clear();
        let mut outer_texts = Vec::new();
        collect_texts(&outer_out.shapes, &mut outer_texts);
        assert!(outer_texts.iter().any(|s| s == "Rings 5–8"), "{outer_texts:?}");
        // Try clicking "Exclude Ring 1" — since it's disabled, ring_exclusion stays Auto!
        let ex_pos = find_button_center(&outer_out.shapes, "Exclude Ring 1").expect("Exclude Ring 1 label");
        let mut ex_click = ctx.run_ui(
            egui::RawInput {
                time: Some(8.0),
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 420.0))),
                events: vec![
                    egui::Event::PointerMoved(ex_pos),
                    egui::Event::PointerButton { pos: ex_pos, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() },
                    egui::Event::PointerButton { pos: ex_pos, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() },
                ],
                ..Default::default()
            },
            |ui| ffs_body(&mut app_outer, ui, &t),
        );
        ex_click.textures_delta.clear();
        assert_eq!(app_outer.ffs.as_ref().unwrap().ring_exclusion, RingExclusionChoice::Auto);
    }

    #[test]
    fn option3_fad_ui_controls_build_params_and_paired_step_evaluation() {
        let (mut app, n_a, n_b) = build_fracture_app();
        // `build_fracture_app` has `Pull` (NonlinearStatic) and `Other` (Static, without fracture data).
        // Add a paired linear-elastic Static fracture step `Elastic` matching `Pull`'s BCs and loads.
        app.session
            .run_script(&json!([
                {"command": "model.step.create", "params": {"name": "Elastic", "procedure": {"type": "static"}, "boundary_conditions": ["clamp"], "loads": ["pull"]}}
            ]))
            .unwrap();

        let dir = scratch_dir("opt3-elastic");
        let n_count = app.session.model.nodes().len();
        let e_count = app.session.model.elements().len();
        std::fs::write(dir.join("model.inp"), "! fieldcraft-units: mm-t-s-N-MPa\n").unwrap();
        let row26 = vec!["0.0"; 26].join(" ");
        std::fs::write(dir.join("wnd0000001_text"), format!("#\n{}", vec!["0.0 0.0 0.0"; n_count].join("\n"))).unwrap();
        std::fs::write(dir.join("wnr0000001_text"), format!("#\n{}", vec!["0.0 0.0 0.0"; n_count].join("\n"))).unwrap();
        std::fs::write(dir.join("wns0000001_text"), format!("#\n{}", vec![row26.as_str(); n_count].join("\n"))).unwrap();
        std::fs::write(dir.join("wes0000001_text"), format!("#\n{}", vec![row26.as_str(); e_count].join("\n"))).unwrap();
        let elastic_dom = |id: &str, node: u32, j_val: f64| -> String {
            let (j1, j2, j3) = (j_val * 0.85, j_val, j_val * 1.02);
            format!(
                "\
 loading: pull  step: 1
     Domain definition:  {id}

        Number of front nodes:    1 Nodes on front:
              {node}
        Direction cosines:   0.000000  1.000000  0.000000
        Tangent vector direction cosines:   0.000000  0.000000  1.000000
        Front order:  1     Verify front: T Domain type:  4
     ** end of domain definition **

                         domain-integral post-processing
                         -------------------------------
 step:     1
 domain id: {id}
 area under q along front:        2.500000E+01

                                             J-integral components
                                          ===========================
 domain        dm1          dm2          dm3          dm4          dm5          dm6          dm7          dm8       total J   killed ele
     1     {j1:.4E}   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {j1:.4E}   (  0)
     2     {j2:.4E}   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {j2:.4E}   (  0)
     3     {j3:.4E}   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   0.0000E+00   {j3:.4E}   (  0)

    average:  {j2:.4E}   minimum:  {j1:.4E}   maximum: {j3:.4E}     ({id})
"
            )
        };
        std::fs::write(dir.join("warp3d.out"), [elastic_dom("cf_0001", n_a, 10.0), elastic_dom("cf_0002", n_b, 16.0)].join("\n")).unwrap();
        app.session.execute("results.read", &json!({"format": "warp3d", "step": "Elastic", "path": dir.to_string_lossy()})).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        let plot = app.plot().unwrap();
        let mut st = FfsState {
            fad_enabled: true,
            fad_option: FadOption::Option3,
            kr_source: KrSource::KjPlaneStrain,
            sigma_ref_full_si: Some(200.0e6),
            k_mat_si: Some(120.0e6),
            ..Default::default()
        };

        // Mode B (elastic_step = None): locks kr_source to elastic_je and omits elastic_step.
        let (p_b, inc_b) = st.build_params("Pull", None, &plot.units, true);
        assert!(!inc_b);
        assert_eq!(p_b["fad"]["option"], "option3");
        assert_eq!(p_b["fad"]["kr_source"], "elastic_je");
        assert!(p_b["fad"].get("elastic_step").is_none());

        // Mode A (elastic_step = Some("Elastic"), elastic_load_scale = Some(1.0)).
        st.elastic_step = Some("Elastic".into());
        st.elastic_load_scale = Some(1.0);
        let (p_a, inc_a) = st.build_params("Pull", None, &plot.units, true);
        assert!(!inc_a);
        assert_eq!(p_a["fad"]["elastic_step"], "Elastic");
        assert_eq!(p_a["fad"]["elastic_load_scale"], 1.0);
        assert_eq!(p_a["fad"]["kr_source"], "elastic_je");

        // Switching back to Option 1 never leaks `elastic_je` even if kr_source held ElasticJe.
        st.fad_option = FadOption::Option1;
        st.kr_source = KrSource::ElasticJe;
        let (p_1, _) = st.build_params("Pull", None, &plot.units, true);
        assert_eq!(p_1["fad"]["kr_source"], "auto");

        // Render fad_body under Option 3 Mode A and verify verdict renders cleanly.
        app.open_fad();
        {
            let ffs = app.ffs.as_mut().unwrap();
            ffs.fad_option = FadOption::Option3;
            ffs.elastic_step = Some("Elastic".into());
            ffs.sigma_ref_full_si = Some(200.0e6);
            ffs.k_mat_si = Some(120.0e6);
        }
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(
            egui::RawInput { time: Some(1.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1000.0, 600.0))), ..Default::default() },
            |ui| fad_body(&mut app, ui, &Tokens::dark()),
        );
        out.textures_delta.clear();
        let mut texts = Vec::new();
        collect_texts(&out.shapes, &mut texts);
        assert!(texts.iter().any(|s| s.contains("ACCEPTABLE") || s.contains("UNACCEPTABLE")), "{texts:?}");
        let ffs = app.ffs.as_ref().unwrap();
        assert!(ffs.last_error.is_none(), "{:?}", ffs.last_error);
        let rep = ffs.report_for("Pull").unwrap();
        assert_eq!(rep.fad.as_ref().unwrap().option, FadOption::Option3);
    }

    #[test]
    fn mat_mpt_tab_build_mat_params_and_subzero_temp_cache_key() {
        let units = DisplaySystem::new(fieldcraft_model::units::Preset::MmTonneS);
        let mut st = FfsState {
            fad_enabled: true,
            fad_tab: FadPanelTab::MatMpt,
            toughness_mode: ToughnessModeChoice::MasterCurve,
            t_0_si: Some(223.15),
            assessment_temp_si: Some(273.15),
            sigma_ref_full_si: Some(200.0e6),
            mat_t_min_si: Some(173.15),
            mat_t_max_si: Some(293.15),
            mat_n_points: 13,
            mat_ref_pressure_si: Some(10.0e6),
            ..Default::default()
        };
        st.sync_buffers(&units);
        let (params, incomplete) = st.build_mat_params("Load", None, &units);
        assert!(!incomplete);
        assert_eq!(params["fad"]["toughness_mode"], "master_curve");
        assert!((params["fad"]["t_0"].as_f64().unwrap() - (-50.0)).abs() < 1e-9);
        assert!((params["mat_sweep"]["t_min"].as_f64().unwrap() - (-100.0)).abs() < 1e-9);
        assert_eq!(params["mat_sweep"]["n_points"], 13);
        assert!((params["mat_sweep"]["ref_pressure"].as_f64().unwrap() - 10.0).abs() < 1e-9);
    }

    fn collect_chart_rects(shapes: &[egui::epaint::ClippedShape], field_fill: Color32) -> Vec<Rect> {
        fn walk(s: &egui::Shape, field_fill: Color32, out: &mut Vec<Rect>) {
            match s {
                egui::Shape::Rect(r) if r.fill == field_fill && r.rect.height() >= 100.0 => out.push(r.rect),
                egui::Shape::Vec(v) => {
                    for child in v {
                        walk(child, field_fill, out);
                    }
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        for cs in shapes {
            walk(&cs.shape, field_fill, &mut out);
        }
        out
    }

    #[test]
    fn layout_invariance_across_frame_zero_and_narrow_panels() {
        let (mut app, _, _) = build_fracture_app();
        {
            let ffs = app.ffs.get_or_insert_with(Default::default);
            ffs.fad_option = FadOption::Option2;
            ffs.sigma_ref_full_si = Some(220.0e6);
            ffs.k_mat_si = Some(80.0e6);
        }
        let t = Tokens::dark();
        let ctx = egui::Context::default();

        // Check both ffs_body and fad_body at frame 0 (unevaluated) vs frame 1 (evaluated).
        for (panel_w, panel_h) in [(800.0, 520.0), (340.0, 520.0)] {
            app.run("results.frame", json!({"step": "Pull", "frame": 0})).unwrap();
            let mut ffs_f0 = ctx.run_ui(
                egui::RawInput { time: Some(1.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(panel_w, panel_h))), ..Default::default() },
                |ui| ffs_body(&mut app, ui, &t),
            );
            ffs_f0.textures_delta.clear();
            let ffs_rects_f0 = collect_chart_rects(&ffs_f0.shapes, t.field);
            assert!(!ffs_rects_f0.is_empty(), "frame 0 ffs_body must allocate chart box at width {panel_w}");

            // Narrow-panel Jump to Inc button must remain visible inside the panel clip rect.
            let mut f0_texts = Vec::new();
            collect_texts(&ffs_f0.shapes, &mut f0_texts);
            let jump_label = f0_texts.iter().find(|s| s.starts_with("Jump to Inc")).expect("Jump to Inc button on frame 0");
            let jump_pos = find_button_center(&ffs_f0.shapes, jump_label).expect("Jump to Inc button center");
            assert!(jump_pos.x > 0.0 && jump_pos.x < panel_w, "Jump to Inc button {jump_pos:?} clipped at width {panel_w}");

            app.run("results.frame", json!({"step": "Pull", "frame": 1})).unwrap();
            let mut ffs_f1 = ctx.run_ui(
                egui::RawInput { time: Some(2.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(panel_w, panel_h))), ..Default::default() },
                |ui| ffs_body(&mut app, ui, &t),
            );
            ffs_f1.textures_delta.clear();
            let ffs_rects_f1 = collect_chart_rects(&ffs_f1.shapes, t.field);
            assert!(!ffs_rects_f1.is_empty(), "frame 1 ffs_body must render chart box at width {panel_w}");
            assert!(
                (ffs_rects_f0[0].top() - ffs_rects_f1[0].top()).abs() < 1.0 && (ffs_rects_f0[0].height() - ffs_rects_f1[0].height()).abs() < 1.0,
                "ffs_body chart shifted between frame 0 ({:?}) and frame 1 ({:?}) at width {panel_w}",
                ffs_rects_f0[0],
                ffs_rects_f1[0]
            );
        }

        // fad_body chart top & height invariance between frame 0 and frame 1.
        app.run("results.frame", json!({"step": "Pull", "frame": 0})).unwrap();
        let mut fad_f0 = ctx.run_ui(
            egui::RawInput { time: Some(3.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 600.0))), ..Default::default() },
            |ui| fad_body(&mut app, ui, &t),
        );
        fad_f0.textures_delta.clear();
        let fad_rects_f0 = collect_chart_rects(&fad_f0.shapes, t.field);
        assert!(!fad_rects_f0.is_empty(), "frame 0 fad_body must render chart box");

        app.run("results.frame", json!({"step": "Pull", "frame": 1})).unwrap();
        let mut fad_f1 = ctx.run_ui(
            egui::RawInput { time: Some(4.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 600.0))), ..Default::default() },
            |ui| fad_body(&mut app, ui, &t),
        );
        fad_f1.textures_delta.clear();
        let fad_rects_f1 = collect_chart_rects(&fad_f1.shapes, t.field);
        assert!(!fad_rects_f1.is_empty(), "frame 1 fad_body must render chart box");
        assert!(
            (fad_rects_f0[0].top() - fad_rects_f1[0].top()).abs() < 1.0 && (fad_rects_f0[0].height() - fad_rects_f1[0].height()).abs() < 1.0,
            "fad_body chart shifted between frame 0 ({:?}) and frame 1 ({:?})",
            fad_rects_f0[0],
            fad_rects_f1[0]
        );
    }

    fn make_mat_point(temp: f64, k_mat: f64, lam: Option<f64>, p_allow: Option<f64>, status: MatPointStatus) -> fieldcraft_engine::ffs::MatPoint {
        fieldcraft_engine::ffs::MatPoint {
            temp_k: temp,
            k_mat_pa_sqrt_m: k_mat,
            k_mat_uncapped_pa_sqrt_m: None,
            delta_t0_k: None,
            max_load_factor: lam,
            p_allow_pa: p_allow,
            limiting_mode: LimitingMode::ElasticPlastic,
            status,
        }
    }

    #[test]
    fn mat_mpt_chart_unit_contract_and_degenerate_sweeps() {
        let t = Tokens::dark();
        let ctx = egui::Context::default();

        // 1. nice_ticks degenerate guards & boundedness.
        assert!(crate::ffs_charts::nice_ticks(10.0, 10.0, 5).is_empty());
        assert!(crate::ffs_charts::nice_ticks(10.0, 5.0, 5).is_empty());
        assert!(crate::ffs_charts::nice_ticks(f64::NAN, 10.0, 5).is_empty());
        assert!(crate::ffs_charts::nice_ticks(0.0, 100.0, 0).is_empty());
        let ticks = crate::ffs_charts::nice_ticks(0.0, 100.0, 5);
        assert!(!ticks.is_empty() && ticks.len() <= 64);

        // 2. Unit-conversion contract across SI and mm-t-s-N-MPa (no double conversion).
        for (preset, temp_val, p_val, expected_x_title, expected_y_title) in
            [(Preset::MKgS, 250.0, 12.5, "T [K]", "P_allow [Pa]"), (Preset::MmTonneS, -20.0, 15.0, "T [°C]", "P_allow [MPa]")]
        {
            let units = DisplaySystem::new(preset);
            let expected_mat_hdr = format!("MAT: {}", with_unit(number(temp_val), Some(units.symbol(Quantity::Temperature))));
            let report = MatReport {
                step: "Load".into(),
                active_warp_step: 1,
                active_frame: Some(1),
                mat_k: Some(temp_val),
                points: vec![
                    // Intentionally unsorted to test sorting by temperature.
                    make_mat_point(temp_val + 40.0, 90.0, Some(1.6), Some(p_val * 1.6), MatPointStatus::LimitLoadGoverned),
                    make_mat_point(temp_val - 20.0, 40.0, None, None, MatPointStatus::SecondaryFractureAtZeroLoad),
                    make_mat_point(temp_val, 65.0, Some(1.0), Some(p_val), MatPointStatus::Converged),
                ],
                diagnostics: Vec::new(),
            };
            let mut out = ctx.run_ui(
                egui::RawInput { time: Some(1.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(600.0, 450.0))), ..Default::default() },
                |ui| draw_mat_chart_pane(ui, Some(&report), &units, false, MAT_CHART_MIN_HEIGHT, &t),
            );
            out.textures_delta.clear();
            let mut texts = Vec::new();
            collect_texts(&out.shapes, &mut texts);
            assert!(texts.iter().any(|s| s == expected_x_title), "missing {expected_x_title} in {texts:?}");
            assert!(texts.iter().any(|s| s == expected_y_title), "missing {expected_y_title} in {texts:?}");
            assert!(texts.iter().any(|s| s == &expected_mat_hdr), "missing {expected_mat_hdr} in {texts:?}");
            assert!(texts.iter().any(|s| s == "MAT"), "missing MAT line label in {texts:?}");
            assert!(texts.iter().any(|s| s == "Sweep table"), "missing collapsed Sweep table header in {texts:?}");
        }

        // 3. Degenerate sweeps: empty, single-point, λ_max fallback, DidNotConverge gap, all-DidNotConverge, mat_k == None.
        let units = DisplaySystem::new(Preset::MKgS);
        let empty_rep =
            MatReport { step: "Load".into(), active_warp_step: 1, active_frame: None, mat_k: None, points: Vec::new(), diagnostics: Vec::new() };
        let mut out_empty = ctx.run_ui(
            egui::RawInput { time: Some(2.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(500.0, 400.0))), ..Default::default() },
            |ui| draw_mat_chart_pane(ui, Some(&empty_rep), &units, false, MAT_CHART_MIN_HEIGHT, &t),
        );
        out_empty.textures_delta.clear();
        let mut empty_texts = Vec::new();
        collect_texts(&out_empty.shapes, &mut empty_texts);
        assert!(empty_texts.iter().any(|s| s.contains("No MAT/MPT sweep points")), "{empty_texts:?}");

        let all_dnc_rep = MatReport {
            step: "Load".into(),
            active_warp_step: 1,
            active_frame: None,
            mat_k: None,
            points: vec![make_mat_point(250.0, 50.0, None, None, MatPointStatus::DidNotConverge)],
            diagnostics: Vec::new(),
        };
        let mut out_dnc = ctx.run_ui(
            egui::RawInput { time: Some(3.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(500.0, 400.0))), ..Default::default() },
            |ui| draw_mat_chart_pane(ui, Some(&all_dnc_rep), &units, false, MAT_CHART_MIN_HEIGHT, &t),
        );
        out_dnc.textures_delta.clear();
        let mut dnc_texts = Vec::new();
        collect_texts(&out_dnc.shapes, &mut dnc_texts);
        assert!(dnc_texts.iter().any(|s| s == "λ_max"), "expected λ_max fallback in {dnc_texts:?}");
        assert!(dnc_texts.iter().any(|s| s.contains("No converged MAT/MPT points")), "{dnc_texts:?}");

        // 4. Right-edge MAT label flips left and X-axis title stays inside the plot rect.
        let find_text_rect = |shapes: &[egui::epaint::ClippedShape], needle: &str| -> Option<Rect> {
            fn walk(s: &egui::Shape, needle: &str) -> Option<Rect> {
                match s {
                    egui::Shape::Text(txt) if txt.galley.text() == needle => Some(Rect::from_min_size(txt.pos, txt.galley.size())),
                    egui::Shape::Vec(v) => v.iter().find_map(|c| walk(c, needle)),
                    _ => None,
                }
            }
            shapes.iter().find_map(|cs| walk(&cs.shape, needle))
        };
        let edge_rep = MatReport {
            step: "Load".into(),
            active_warp_step: 1,
            active_frame: Some(1),
            mat_k: Some(290.0),
            points: vec![
                make_mat_point(230.0, 40.0, Some(0.8), Some(10.0), MatPointStatus::Converged),
                make_mat_point(290.0, 80.0, Some(1.5), Some(18.0), MatPointStatus::Converged),
            ],
            diagnostics: Vec::new(),
        };
        let mut out_edge = ctx.run_ui(
            egui::RawInput { time: Some(4.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(500.0, 400.0))), ..Default::default() },
            |ui| draw_mat_chart_pane(ui, Some(&edge_rep), &units, false, MAT_CHART_MIN_HEIGHT, &t),
        );
        out_edge.textures_delta.clear();
        let edge_rects = collect_chart_rects(&out_edge.shapes, t.field);
        let plot_rect = edge_rects[0];
        let x_title_rect = find_text_rect(&out_edge.shapes, "T [K]").expect("T [K] title");
        let mat_rect = find_text_rect(&out_edge.shapes, "MAT").expect("MAT label");
        assert!(x_title_rect.bottom() <= plot_rect.bottom(), "x-axis title {x_title_rect:?} should stay inside plot {plot_rect:?}");
        assert!(mat_rect.right() <= plot_rect.right(), "MAT label {mat_rect:?} should flip inside right edge of {plot_rect:?}");
    }

    #[test]
    fn inspect_json_additive_fields_and_unit_switch_mat_cache_clear() {
        let mut st = FfsState::default();
        let initial = st.inspect_json(true, false);
        for key in [
            "open",
            "fad_open",
            "chart_tab",
            "step",
            "selected_domain",
            "active_frame",
            "acceptable",
            "reserve_factor",
            "stations",
            "worst_spread_status",
        ] {
            assert!(initial.get(key).is_some(), "missing existing key {key}");
        }
        assert_eq!(initial["fad_tab"], "fad");
        assert!(initial["units_label"].is_null());
        assert!(initial["mat"].is_null());
        assert!(initial["mat_status_counts"].is_null());
        assert!(initial["last_error"].is_null());
        assert!(initial["mat_last_error"].is_null());

        let si = DisplaySystem::new(Preset::MKgS);
        st.sync_buffers(&si);
        st.fad_tab = FadPanelTab::MatMpt;
        st.last_error = Some("ffs err".into());
        st.mat_last_error = Some("mat err".into());
        st.mat_cache_key = Some(MatCacheKey {
            step: "Load".into(),
            revision: 1,
            results_stored: 1,
            active_frame: Some(1),
            units_label: si.label(),
            params_fingerprint: "fp".into(),
        });
        st.cached_mat_report = Some(Arc::new(MatReport {
            step: "Load".into(),
            active_warp_step: 1,
            active_frame: Some(1),
            mat_k: Some(250.0),
            points: vec![
                make_mat_point(230.0, 40.0, None, None, MatPointStatus::SecondaryFractureAtZeroLoad),
                make_mat_point(250.0, 65.0, Some(1.0), Some(12.5), MatPointStatus::Converged),
                make_mat_point(270.0, 80.0, Some(1.4), Some(17.5), MatPointStatus::LimitLoadGoverned),
                make_mat_point(290.0, 90.0, None, None, MatPointStatus::DidNotConverge),
            ],
            diagnostics: Vec::new(),
        }));

        let populated = st.inspect_json(true, true);
        assert_eq!(populated["fad_tab"], "mat_mpt");
        assert_eq!(populated["units_label"], si.label());
        assert_eq!(populated["mat"], 250.0);
        assert_eq!(populated["last_error"], "ffs err");
        assert_eq!(populated["mat_last_error"], "mat err");
        assert_eq!(
            populated["mat_status_counts"],
            json!({
                "converged": 1,
                "limit_load_governed": 1,
                "secondary_fracture_at_zero_load": 1,
                "did_not_converge": 1,
            })
        );

        // Switching display units clears cached_mat_report, mat_cache_key, and mat_last_error.
        let mm = DisplaySystem::new(Preset::MmTonneS);
        st.sync_buffers(&mm);
        assert!(st.cached_mat_report.is_none());
        assert!(st.mat_cache_key.is_none());
        assert!(st.mat_last_error.is_none());

        let after_switch = st.inspect_json(true, true);
        assert_eq!(after_switch["units_label"], mm.label());
        assert!(after_switch["mat"].is_null());
        assert!(after_switch["mat_status_counts"].is_null());
        assert!(after_switch["mat_last_error"].is_null());
        assert_eq!(after_switch["last_error"], "ffs err");
    }

    #[test]
    fn reload_notice_keys_on_nonzero_opened_and_resets_on_new_document() {
        let mut st = FfsState::default();
        let ctx = egui::Context::default();
        let t = Tokens::dark();
        let collect = |out: &egui::FullOutput| {
            fn walk(s: &egui::Shape, acc: &mut Vec<String>) {
                match s {
                    egui::Shape::Text(tx) => acc.push(tx.galley.text().to_string()),
                    egui::Shape::Vec(v) => v.iter().for_each(|x| walk(x, acc)),
                    _ => {}
                }
            }
            let mut texts = Vec::new();
            out.shapes.iter().for_each(|cs| walk(&cs.shape, &mut texts));
            texts
        };

        // opened == 0 never shows the banner.
        let mut out0 = ctx.run_ui(egui::RawInput::default(), |ui| draw_reload_notice_banner(ui, &mut st, 0, &t));
        out0.textures_delta.clear();
        assert!(!collect(&out0).iter().any(|s| s.contains("reset to defaults")));
        assert_eq!(st.reload_notice_opened, None);

        // First non-zero opened shows the banner.
        let mut out1 = ctx.run_ui(egui::RawInput::default(), |ui| draw_reload_notice_banner(ui, &mut st, 7, &t));
        out1.textures_delta.clear();
        assert!(collect(&out1).iter().any(|s| s.contains("reset to defaults")));
        assert_eq!(st.reload_notice_opened, Some(7));
        assert!(!st.reload_notice_dismissed);

        // Dismissing keeps it hidden for the same opened id.
        st.reload_notice_dismissed = true;
        let mut out2 = ctx.run_ui(egui::RawInput::default(), |ui| draw_reload_notice_banner(ui, &mut st, 7, &t));
        out2.textures_delta.clear();
        assert!(!collect(&out2).iter().any(|s| s.contains("reset to defaults")));

        // Opening a different document resets dismissed and shows the banner again.
        let mut out3 = ctx.run_ui(egui::RawInput::default(), |ui| draw_reload_notice_banner(ui, &mut st, 8, &t));
        out3.textures_delta.clear();
        assert!(collect(&out3).iter().any(|s| s.contains("reset to defaults")));
        assert_eq!(st.reload_notice_opened, Some(8));
        assert!(!st.reload_notice_dismissed);
    }

    #[test]
    fn fad_verdict_header_replaces_bottom_headline_and_formats_copy_summary() {
        let (mut app, _, _) = build_fracture_app();
        app.run("results.frame", json!({"step": "Pull", "frame": 1})).unwrap();
        {
            let ffs = app.ffs.get_or_insert_with(Default::default);
            ffs.fad_option = FadOption::Option1;
            ffs.sigma_ref_full_si = Some(220.0e6);
            ffs.k_mat_si = Some(80.0e6);
        }
        let ctx = egui::Context::default();
        let t = Tokens::dark();
        let mut out = ctx.run_ui(
            egui::RawInput { time: Some(1.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 600.0))), ..Default::default() },
            |ui| fad_body(&mut app, ui, &t),
        );
        out.textures_delta.clear();
        let mut texts = Vec::new();
        collect_texts(&out.shapes, &mut texts);

        let verdict_headers = texts.iter().filter(|s| s.contains("ACCEPTABLE") || s.contains("UNACCEPTABLE")).count();
        assert_eq!(verdict_headers, 1, "expected exactly 1 verdict header (no duplicate bottom headline), got {texts:?}");
        assert!(texts.iter().any(|s| s.contains("Copy summary")), "expected Copy summary button");
        assert!(texts.iter().any(|s| s.contains("K_eff =") && s.contains("K_r,allow =")), "expected secondary line below FAD chart");

        let units = app.plot().expect("plot").units.clone();
        let state = app.ffs.as_ref().expect("ffs state");
        let report = state.report_for("Pull").expect("cached Pull report");
        let fad = report.fad.as_ref().expect("fad summary");
        let v = fad.active_verdict.as_ref().expect("active verdict");
        let summary = format_fad_summary("Pull", report, v, state.fad_option, &units, None);
        assert!(summary.contains("Step Pull"), "summary missing step: {summary}");
        assert!(summary.contains("Option 1"), "summary missing option: {summary}");
        assert!(summary.contains("RF ="), "summary missing RF: {summary}");
        assert!(summary.contains("L_r ="), "summary missing L_r: {summary}");
        assert!(summary.contains("K_r ="), "summary missing K_r: {summary}");
        assert!(summary.contains(&v.domain_id), "summary missing station: {summary}");
    }

    #[test]
    fn pinned_fad_snapshot_pin_clear_and_reload_reset() {
        let (mut app, _, _) = build_fracture_app();
        app.run("results.frame", json!({"step": "Pull", "frame": 1})).unwrap();
        {
            let ffs = app.ffs.get_or_insert_with(Default::default);
            ffs.fad_option = FadOption::Option1;
            ffs.sigma_ref_full_si = Some(220.0e6);
            ffs.k_mat_si = Some(80.0e6);
        }
        let t = Tokens::dark();
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(
            egui::RawInput { time: Some(1.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 600.0))), ..Default::default() },
            |ui| fad_body(&mut app, ui, &t),
        );
        out.textures_delta.clear();
        let pin_center = find_button_center(&out.shapes, "Pin").expect("Pin button");

        let click_pin = egui::RawInput {
            time: Some(2.0),
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 600.0))),
            events: vec![
                egui::Event::PointerMoved(pin_center),
                egui::Event::PointerButton { pos: pin_center, button: egui::PointerButton::Primary, pressed: true, modifiers: egui::Modifiers::NONE },
                egui::Event::PointerButton {
                    pos: pin_center,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let _ = ctx.run_ui(click_pin, |ui| fad_body(&mut app, ui, &t));
        assert!(app.ffs.as_ref().and_then(|s| s.pinned_fad.as_ref()).is_some(), "clicking Pin must capture PinnedFadSnapshot");

        // Second frame shows Clear pin; clicking it clears pinned_fad.
        let mut out2 = ctx.run_ui(
            egui::RawInput { time: Some(3.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 600.0))), ..Default::default() },
            |ui| {
                fad_body(&mut app, ui, &t);
            },
        );
        out2.textures_delta.clear();
        let clear_center = find_button_center(&out2.shapes, "Clear pin").expect("Clear pin button");
        let _ = ctx.run_ui(
            egui::RawInput {
                time: Some(3.0),
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 600.0))),
                events: vec![
                    egui::Event::PointerMoved(clear_center),
                    egui::Event::PointerButton {
                        pos: clear_center,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::NONE,
                    },
                    egui::Event::PointerButton {
                        pos: clear_center,
                        button: egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            },
            |ui| fad_body(&mut app, ui, &t),
        );
        assert!(app.ffs.as_ref().and_then(|s| s.pinned_fad.as_ref()).is_none(), "clicking Clear pin must clear pinned_fad");

        // Reload notice on new opened id also clears pinned_fad.
        let st = app.ffs.as_mut().expect("ffs state");
        st.pinned_fad = Some(PinnedFadSnapshot {
            label: "Pull".to_string(),
            step: "Pull".to_string(),
            trajectory: vec![(0.2, 0.3)],
            active_point: Some((0.2, 0.3)),
            reserve_factor: Some(1.5),
            acceptable: Some(true),
        });
        st.sync_reload_notice(42);
        assert!(st.pinned_fad.is_none(), "sync_reload_notice on new opened id must clear pinned_fad");
    }

    #[test]
    fn stale_input_badge_tracks_mismatched_fad_and_mat_keys() {
        let (mut app, _, _) = build_fracture_app();
        app.run("results.frame", json!({"step": "Pull", "frame": 1})).unwrap();
        {
            let ffs = app.ffs.get_or_insert_with(Default::default);
            ffs.fad_option = FadOption::Option1;
            ffs.sigma_ref_full_si = Some(220.0e6);
            ffs.k_mat_si = Some(80.0e6);
        }
        let ctx = egui::Context::default();
        let t = Tokens::dark();
        let mut out_init = ctx.run_ui(
            egui::RawInput { time: Some(1.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 600.0))), ..Default::default() },
            |ui| fad_body(&mut app, ui, &t),
        );
        out_init.textures_delta.clear();

        // Freshly evaluated state is not stale.
        assert!(!app.ffs.as_ref().unwrap().is_fad_stale());

        // Mutate an input to a failing/invalid value so cache_key updates while evaluated_cache_key stays on the last good report.
        app.ffs.as_mut().unwrap().sigma_ref_full_si = Some(-10.0);
        let mut out_stale = ctx.run_ui(
            egui::RawInput { time: Some(2.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 600.0))), ..Default::default() },
            |ui| fad_body(&mut app, ui, &t),
        );
        out_stale.textures_delta.clear();
        let mut texts = Vec::new();
        collect_texts(&out_stale.shapes, &mut texts);
        assert!(app.ffs.as_ref().unwrap().is_fad_stale(), "expected FAD state to be stale after failed re-eval");
        assert!(texts.iter().any(|s| s.contains("Inputs changed — re-evaluate")), "expected stale badge on FAD tab, got {texts:?}");

        // Switch to MAT / MPT tab and verify MAT stale tracking when mat_incomplete is true.
        {
            let ffs = app.ffs.as_mut().unwrap();
            ffs.fad_tab = FadPanelTab::MatMpt;
            ffs.sigma_ref_full_si = Some(220.0e6);
            ffs.k_mat_si = Some(80.0e6);
            ffs.cached_mat_report = Some(Arc::new(MatReport {
                step: "Pull".to_string(),
                active_warp_step: 1,
                active_frame: None,
                mat_k: Some(250.0),
                points: vec![make_mat_point(250.0, 80.0e6, Some(1.0), Some(12.0e6), MatPointStatus::Converged)],
                diagnostics: Vec::new(),
            }));
            // Leave mat_t_min_si = None so mat_incomplete = true.
            ffs.mat_t_min_si = None;
        }
        let mut out_mat = ctx.run_ui(
            egui::RawInput { time: Some(3.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 600.0))), ..Default::default() },
            |ui| fad_body(&mut app, ui, &t),
        );
        out_mat.textures_delta.clear();
        let mut mat_texts = Vec::new();
        collect_texts(&out_mat.shapes, &mut mat_texts);
        assert!(app.ffs.as_ref().unwrap().is_mat_stale(), "expected MAT state to be stale when mat_incomplete is true");
        assert!(mat_texts.iter().any(|s| s.contains("Inputs changed — re-evaluate")), "expected stale badge on MAT tab, got {mat_texts:?}");
    }

    #[test]
    fn empty_state_checklist_and_help_popover_render() {
        let (mut app, _, _) = build_fracture_app();
        app.run("results.deformed", json!({"step": "Other"})).unwrap();
        let plot = app.plot().expect("plot");
        let ctx = egui::Context::default();
        let t = Tokens::dark();
        let mut ready = true;
        let mut out = ctx.run_ui(
            egui::RawInput { time: Some(1.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(600.0, 400.0))), ..Default::default() },
            |ui| {
                draw_workflow_help_popover(ui, &t);
                ready = check_fracture_ready(&app, &plot, ui, &t);
            },
        );
        out.textures_delta.clear();
        assert!(!ready);
        let mut texts = Vec::new();
        collect_texts(&out.shapes, &mut texts);
        assert!(texts.iter().any(|s| s == "?"), "expected header ? popover button in {texts:?}");
        assert!(texts.iter().any(|s| s.contains("has no crack-front fracture results")), "{texts:?}");
        assert!(texts.iter().any(|s| s.contains("1. Define crack_front set")), "{texts:?}");
        assert!(texts.iter().any(|s| s.contains("2. Solve Static or NonlinearStatic")), "{texts:?}");
        assert!(texts.iter().any(|s| s.contains("3. Open FFS / FAD to evaluate")), "{texts:?}");
    }

    #[test]
    fn inline_buffer_validation_rules_and_error_highlighting() {
        assert_eq!(validate_buf("", NumRule::Positive), None);
        assert_eq!(validate_buf("abc", NumRule::Positive), Some("Enter a finite number"));
        assert_eq!(validate_buf("NaN", NumRule::AnyFinite), Some("Enter a finite number"));
        assert_eq!(validate_buf("-5", NumRule::Positive), Some("Must be > 0"));
        assert_eq!(validate_buf("0", NumRule::Positive), Some("Must be > 0"));
        assert_eq!(validate_buf("-0.1", NumRule::NonNegative), Some("Must be ≥ 0"));
        assert_eq!(validate_buf("0", NumRule::NonNegative), None);
        assert_eq!(validate_buf("1", NumRule::NonPositive), Some("Must be ≤ 0"));
        assert_eq!(validate_buf("-10", NumRule::NonPositive), None);
        assert_eq!(validate_buf("1.0", NumRule::UnitOpen), Some("Must be in (0, 1)"));
        assert_eq!(validate_buf("0.05", NumRule::UnitOpen), None);
        assert_eq!(validate_buf("0.5", NumRule::Poisson), Some("Must be in (−1, 0.5)"));
        assert_eq!(validate_buf("0.3", NumRule::Poisson), None);

        let (mut app, _, _) = build_fracture_app();
        app.run("results.frame", json!({"step": "Pull", "frame": 1})).unwrap();
        let units = app.plot().expect("plot").units.clone();
        let ctx = egui::Context::default();
        let t = Tokens::dark();

        // Negative K_mat & non-numeric sigma_ref_full highlight inline and block eval.
        {
            let ffs = app.ffs.get_or_insert_with(Default::default);
            ffs.sync_buffers(&units);
            ffs.buffers.k_mat = "-5".to_string();
            ffs.buffers.sigma_ref_full = "bad".to_string();
            assert!(ffs.has_invalid_fad_buffers());
        }
        let mut out_fad = ctx.run_ui(
            egui::RawInput { time: Some(1.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 600.0))), ..Default::default() },
            |ui| fad_body(&mut app, ui, &t),
        );
        out_fad.textures_delta.clear();
        let mut fad_texts = Vec::new();
        collect_texts(&out_fad.shapes, &mut fad_texts);
        assert!(fad_texts.iter().any(|s| s == "Must be > 0"), "expected negative K_mat error in {fad_texts:?}");
        assert!(fad_texts.iter().any(|s| s == "Enter a finite number"), "expected finite error in {fad_texts:?}");
        assert!(app.ffs.as_ref().unwrap().last_error.is_none(), "invalid buffer should skip results.ffs call");

        // Inverted MAT T_min >= T_max & sweep points < 2 highlight inline and block eval.
        let mut st = FfsState::default();
        st.sync_buffers(&units);
        st.buffers.mat_t_min = "350".to_string();
        st.buffers.mat_t_max = "250".to_string();
        st.mat_t_min_si = Some(350.0);
        st.mat_t_max_si = Some(250.0);
        st.mat_n_points = 1;
        assert!(st.has_invalid_mat_buffers());
        let mut out_mat = ctx.run_ui(
            egui::RawInput { time: Some(2.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(600.0, 400.0))), ..Default::default() },
            |ui| draw_mat_inputs(ui, &mut st, &units, &t),
        );
        out_mat.textures_delta.clear();
        let mut mat_texts = Vec::new();
        collect_texts(&out_mat.shapes, &mut mat_texts);
        assert!(mat_texts.iter().any(|s| s == "T_min must be < T_max"), "expected inverted MAT range error in {mat_texts:?}");
        assert!(mat_texts.iter().any(|s| s == "Must be ≥ 2"), "expected sweep points error in {mat_texts:?}");
    }

    #[test]
    fn progressive_disclosure_collapses_override_groups_by_default() {
        let units = DisplaySystem::new(Preset::MKgS);
        let ctx = egui::Context::default();
        let t = Tokens::dark();

        let mut st = FfsState::default();
        st.sync_buffers(&units);
        let mut out_closed = ctx.run_ui(
            egui::RawInput { time: Some(1.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(600.0, 800.0))), ..Default::default() },
            |ui| {
                draw_fad_inputs(ui, &mut st, None, &[], &[], &units, &t);
                draw_mat_inputs(ui, &mut st, &units, &t);
            },
        );
        out_closed.textures_delta.clear();
        let mut closed_texts = Vec::new();
        collect_texts(&out_closed.shapes, &mut closed_texts);
        assert!(closed_texts.iter().any(|s| s.contains("Material & curve overrides")));
        assert!(closed_texts.iter().any(|s| s.contains("Method A partial safety factors")));
        assert!(closed_texts.iter().any(|s| s.contains("Secondary / residual stress")));
        assert!(closed_texts.iter().any(|s| s.contains("Reference pressure override")));
        assert!(!closed_texts.iter().any(|s| s.contains("σ_uts")), "overrides should start collapsed: {closed_texts:?}");
        assert!(!closed_texts.iter().any(|s| s.contains("PSF p / sr / K")), "PSFs should start collapsed: {closed_texts:?}");
        assert!(!closed_texts.iter().any(|s| s.contains("P_ref")), "P_ref should start collapsed: {closed_texts:?}");

        // Overriding fields opens their respective groups by default on fresh id scope.
        let mut st_open = FfsState::default();
        st_open.sync_buffers(&units);
        st_open.sigma_uts_si = Some(450.0e6);
        st_open.method_a_enabled = true;
        st_open.secondary_enabled = true;
        st_open.mat_ref_pressure_si = Some(10.0e6);
        let mut out_open = ctx.run_ui(
            egui::RawInput { time: Some(2.0), screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(600.0, 900.0))), ..Default::default() },
            |ui| {
                ui.push_id("open_override", |ui| {
                    draw_fad_inputs(ui, &mut st_open, None, &[], &[], &units, &t);
                    draw_mat_inputs(ui, &mut st_open, &units, &t);
                });
            },
        );
        out_open.textures_delta.clear();
        let mut open_texts = Vec::new();
        collect_texts(&out_open.shapes, &mut open_texts);
        assert!(open_texts.iter().any(|s| s.contains("σ_uts")), "override group should open when σ_uts is set: {open_texts:?}");
        assert!(open_texts.iter().any(|s| s.contains("PSF p / sr / K")), "PSF group should open when enabled: {open_texts:?}");
        assert!(open_texts.iter().any(|s| s.contains("Mode / Scaling")), "secondary group should open when enabled: {open_texts:?}");
        assert!(open_texts.iter().any(|s| s.contains("P_ref")), "P_ref group should open when set: {open_texts:?}");
    }
}
