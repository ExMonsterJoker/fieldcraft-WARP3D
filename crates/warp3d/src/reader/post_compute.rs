//! Read-only open-world scanner for WARP3D commands following the first `compute` statement.

use std::collections::BTreeMap;

use super::directives::{SkipMode, is_domain_or_output_terminator, is_top_level_directive, matchs};
use super::lex::{Record, TailScanner};
use super::{PostComputeMutation, PostComputeSummary, ReadError, StoppedAt};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum PostComputeMutationKind {
    ReleaseConstraints,
    DeleteElements,
    Constraints,
    Multipoint,
    Elements,
    Incidences,
    Coordinates,
    Material,
    CrackGrowth,
    LoadingPattern,
    TieMesh,
    Contact,
    Restart,
    Retrieve,
    Initial,
    Thermal,
    Functionally,
    Crystal,
    Surface,
}

impl PostComputeMutationKind {
    fn as_str(self) -> &'static str {
        match self {
            PostComputeMutationKind::ReleaseConstraints => "release_constraints",
            PostComputeMutationKind::DeleteElements => "delete_elements",
            PostComputeMutationKind::Constraints => "constraints",
            PostComputeMutationKind::Multipoint => "multipoint",
            PostComputeMutationKind::Elements => "elements",
            PostComputeMutationKind::Incidences => "incidences",
            PostComputeMutationKind::Coordinates => "coordinates",
            PostComputeMutationKind::Material => "material",
            PostComputeMutationKind::CrackGrowth => "crack_growth",
            PostComputeMutationKind::LoadingPattern => "loading_pattern",
            PostComputeMutationKind::TieMesh => "tie_mesh",
            PostComputeMutationKind::Contact => "contact",
            PostComputeMutationKind::Restart => "restart",
            PostComputeMutationKind::Retrieve => "retrieve",
            PostComputeMutationKind::Initial => "initial_conditions",
            PostComputeMutationKind::Thermal => "thermal",
            PostComputeMutationKind::Functionally => "functionally_graded",
            PostComputeMutationKind::Crystal => "crystal_plasticity",
            PostComputeMutationKind::Surface => "surface",
        }
    }
}

enum ScanState {
    TopLevel,
    InDomain,
    InOutput,
    InLoadingWaitKind { file: Option<String>, line: usize },
    InSkippedBlock(SkipMode),
}

struct ScanAccumulator {
    compute_count: usize,
    output_count: usize,
    domain_count: usize,
    mutations: BTreeMap<PostComputeMutationKind, (Option<String>, usize, usize)>,
}

impl ScanAccumulator {
    fn new() -> Self {
        Self { compute_count: 0, output_count: 0, domain_count: 0, mutations: BTreeMap::new() }
    }

    fn record_mutation(&mut self, kind: PostComputeMutationKind, file: Option<String>, line: usize) {
        self.mutations.entry(kind).and_modify(|(_, _, count)| *count = count.saturating_add(1)).or_insert((file, line, 1));
    }

    fn record_mutation_at(&mut self, kind: PostComputeMutationKind, rec: &Record) {
        let file = if rec.is_root { None } else { Some(rec.file.clone()) };
        self.record_mutation(kind, file, rec.line);
    }
}

fn handle_top_level(rec: &Record, acc: &mut ScanAccumulator) -> Option<ScanState> {
    let Some(t0_obj) = rec.tok_obj(0) else {
        return Some(ScanState::TopLevel);
    };
    if t0_obj.quoted {
        return Some(ScanState::TopLevel);
    }
    let t0 = t0_obj.text.as_str();
    let t1_obj = rec.tok_obj(1);

    if matchs(t0, "stop", 4) || matchs(t0, "exit", 4) || matchs(t0, "quit", 4) {
        return None;
    }

    if matchs(t0, "compute", 4) {
        let is_integral = t1_obj.is_some_and(|t1| !t1.quoted && (matchs(&t1.text, "domain", 5) || matchs(&t1.text, "interaction", 5)));
        if !is_integral {
            acc.compute_count = acc.compute_count.saturating_add(1);
        }
        return Some(ScanState::TopLevel);
    }

    if matchs(t0, "domain", 5) {
        acc.domain_count = acc.domain_count.saturating_add(1);
        return Some(ScanState::InDomain);
    }

    if matchs(t0, "output", 6) {
        acc.output_count = acc.output_count.saturating_add(1);
        return Some(ScanState::InOutput);
    }

    if matchs(t0, "loading", 7) {
        let rest = rec.tokens.get(2..).unwrap_or(&[]);
        if rest.iter().any(|t| !t.quoted && (matchs(&t.text, "nonlinear", 7) || matchs(&t.text, "dynamic", 7))) {
            return Some(ScanState::InSkippedBlock(SkipMode::General));
        }
        if rest.iter().any(|t| !t.quoted && (matchs(&t.text, "nodal", 5) || matchs(&t.text, "element", 7))) {
            acc.record_mutation_at(PostComputeMutationKind::LoadingPattern, rec);
            return Some(ScanState::InSkippedBlock(SkipMode::General));
        }
        let file = if rec.is_root { None } else { Some(rec.file.clone()) };
        return Some(ScanState::InLoadingWaitKind { file, line: rec.line });
    }

    if ((matchs(t0, "nonlinear", 7) || matchs(t0, "dynamic", 7) || matchs(t0, "solution", 4))
        && t1_obj.is_some_and(|t1| !t1.quoted && (matchs(&t1.text, "analysis", 5) || matchs(&t1.text, "parameters", 5))))
        || (matchs(t0, "analysis", 5) && t1_obj.is_some_and(|t1| !t1.quoted && matchs(&t1.text, "parameters", 5)))
        || matchs(t0, "parameters", 5)
    {
        return Some(ScanState::InSkippedBlock(SkipMode::Parameters));
    }

    if matchs(t0, "material", 8) {
        if t1_obj.is_some_and(|t1| !t1.quoted && matchs(&t1.text, "messages", 4)) {
            return Some(ScanState::TopLevel);
        }
        acc.record_mutation_at(PostComputeMutationKind::Material, rec);
        return Some(ScanState::InSkippedBlock(SkipMode::General));
    }

    if matchs(t0, "tie", 3) && t1_obj.is_some_and(|t1| !t1.quoted && matchs(&t1.text, "mesh", 4)) {
        acc.record_mutation_at(PostComputeMutationKind::TieMesh, rec);
        return Some(ScanState::InSkippedBlock(SkipMode::General));
    }

    let simple_mutation = if matchs(t0, "release", 7) {
        Some(PostComputeMutationKind::ReleaseConstraints)
    } else if matchs(t0, "delete", 6) {
        Some(PostComputeMutationKind::DeleteElements)
    } else if matchs(t0, "constraints", 11) {
        Some(PostComputeMutationKind::Constraints)
    } else if matchs(t0, "multipoint", 10) {
        Some(PostComputeMutationKind::Multipoint)
    } else if matchs(t0, "elements", 8) {
        Some(PostComputeMutationKind::Elements)
    } else if matchs(t0, "incidences", 5) {
        Some(PostComputeMutationKind::Incidences)
    } else if matchs(t0, "coordinates", 5) {
        Some(PostComputeMutationKind::Coordinates)
    } else if matchs(t0, "crack", 5) {
        Some(PostComputeMutationKind::CrackGrowth)
    } else if matchs(t0, "contact", 4) {
        Some(PostComputeMutationKind::Contact)
    } else if matchs(t0, "restart", 4) {
        Some(PostComputeMutationKind::Restart)
    } else if matchs(t0, "retrieve", 4) {
        Some(PostComputeMutationKind::Retrieve)
    } else if matchs(t0, "initial", 4) {
        Some(PostComputeMutationKind::Initial)
    } else if matchs(t0, "thermal", 4) {
        Some(PostComputeMutationKind::Thermal)
    } else if matchs(t0, "functionally", 4) {
        Some(PostComputeMutationKind::Functionally)
    } else if matchs(t0, "crystal", 7) {
        Some(PostComputeMutationKind::Crystal)
    } else if matchs(t0, "surface", 7) {
        Some(PostComputeMutationKind::Surface)
    } else {
        None
    };

    if let Some(kind) = simple_mutation {
        acc.record_mutation_at(kind, rec);
        return Some(ScanState::InSkippedBlock(SkipMode::General));
    }

    Some(ScanState::TopLevel)
}

/// Scan the post-`compute` tail in read-only mode starting at `first_compute`.
/// Returns `Err` only on cooperative cancellation (`progress::check()`).
pub(crate) fn scan(first_compute: Record, tail: &mut TailScanner<'_>) -> Result<PostComputeSummary, ReadError> {
    let mut acc = ScanAccumulator::new();
    let Some(mut state) = handle_top_level(&first_compute, &mut acc) else {
        let (unopened_includes, unopened_include_count, truncated) = tail.take_summary_parts();
        return Ok(PostComputeSummary {
            compute_count: acc.compute_count,
            output_count: acc.output_count,
            domain_count: acc.domain_count,
            unopened_includes,
            unopened_include_count,
            mutations: Vec::new(),
            truncated,
        });
    };

    while let Some(rec) = tail.next_tail_record()? {
        match state {
            ScanState::TopLevel => {
                let Some(next_state) = handle_top_level(&rec, &mut acc) else {
                    break;
                };
                state = next_state;
            }
            ScanState::InDomain | ScanState::InOutput => {
                if is_domain_or_output_terminator(&rec) {
                    tail.push_back(rec);
                    state = ScanState::TopLevel;
                }
            }
            ScanState::InSkippedBlock(mode) => {
                if mode == SkipMode::Parameters
                    && rec.tok_obj(0).is_some_and(|t0| !t0.quoted && matchs(&t0.text, "material", 8))
                    && rec.tok_obj(1).is_some_and(|t1| !t1.quoted && matchs(&t1.text, "messages", 4))
                {
                    continue;
                }
                if is_top_level_directive(&rec) {
                    tail.push_back(rec);
                    state = ScanState::TopLevel;
                }
            }
            ScanState::InLoadingWaitKind { ref file, line } => {
                if is_top_level_directive(&rec) {
                    tail.push_back(rec);
                    state = ScanState::TopLevel;
                } else if let Some(t0_obj) = rec.tok_obj(0)
                    && !t0_obj.quoted
                {
                    let t0 = t0_obj.text.as_str();
                    if matchs(t0, "nonlinear", 7) || matchs(t0, "dynamic", 7) || matchs(t0, "step", 4) {
                        state = ScanState::InSkippedBlock(SkipMode::General);
                    } else if matchs(t0, "nodal", 5) || matchs(t0, "element", 7) {
                        acc.record_mutation(PostComputeMutationKind::LoadingPattern, file.clone(), line);
                        state = ScanState::InSkippedBlock(SkipMode::General);
                    } else {
                        state = ScanState::InSkippedBlock(SkipMode::General);
                    }
                } else {
                    state = ScanState::InSkippedBlock(SkipMode::General);
                }
            }
        }
    }

    let (unopened_includes, unopened_include_count, truncated) = tail.take_summary_parts();
    let mutations = acc
        .mutations
        .into_iter()
        .map(|(kind, (file, line, count))| PostComputeMutation { kind: kind.as_str().to_string(), file, line, count })
        .collect();

    Ok(PostComputeSummary {
        compute_count: acc.compute_count,
        output_count: acc.output_count,
        domain_count: acc.domain_count,
        unopened_includes,
        unopened_include_count,
        mutations,
        truncated,
    })
}

/// Build up to 3 consolidated post-`compute` warnings from `stopped_at` and `summary`.
pub(crate) fn build_warnings(stopped_at: &StoppedAt, summary: &PostComputeSummary) -> Vec<String> {
    let mut warnings = Vec::with_capacity(3);
    warnings.push(format!(
        "model frozen at first compute ({}:{}); {} compute command(s), {} output(s), and {} domain block(s) scanned post-compute without importing history",
        stopped_at.file, stopped_at.line, summary.compute_count, summary.output_count, summary.domain_count
    ));

    if !summary.mutations.is_empty() {
        let items: Vec<String> = summary
            .mutations
            .iter()
            .map(|m| {
                let loc = match &m.file {
                    Some(f) => format!("{f}:{}", m.line),
                    None => format!("line {}", m.line),
                };
                format!("{} ({loc}, ×{})", m.kind, m.count)
            })
            .collect();
        warnings.push(format!("post-compute model changes were not imported: {}", items.join(", ")));
    }

    if !summary.unopened_includes.is_empty() || summary.truncated {
        let mut clauses = Vec::new();
        if !summary.unopened_includes.is_empty() {
            let mut clause =
                format!("unopened post-compute *input include(s) were not inspected for model changes: {}", summary.unopened_includes.join(", "));
            if summary.unopened_include_count > summary.unopened_includes.len() {
                let extra = summary.unopened_include_count - summary.unopened_includes.len();
                clause.push_str(&format!(", plus {extra} more occurrence(s)"));
            }
            clauses.push(clause);
        }
        if summary.truncated {
            clauses.push("post-compute scan truncated at tail limit".to_string());
        }
        warnings.push(clauses.join("; "));
    }

    warnings
}
