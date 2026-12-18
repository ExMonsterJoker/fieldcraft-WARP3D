//! Fork-owned 2D chart helpers for the API 579-1 Fitness-for-Service (FFS) and FAD panels.

use egui::{Color32, FontId, Rect, Stroke, pos2, vec2};

use crate::ffs_panel::{AXIS_BOTTOM, AXIS_LEFT, AXIS_RIGHT, AXIS_TOP};
use crate::theme::Tokens;

/// Renders a fixed-height empty chart box with centered dim message text so unevaluated or
/// unavailable chart states preserve identical vertical layout height.
pub(crate) fn draw_empty_chart_box(ui: &mut egui::Ui, total_height: f32, message: &str, t: &Tokens) {
    let h = if total_height.is_finite() { total_height.max(AXIS_TOP + AXIS_BOTTOM + 20.0) } else { 168.0 };
    let (outer, _) = ui.allocate_exact_size(vec2(ui.available_width().max(120.0), h), egui::Sense::hover());
    let rect = Rect::from_min_max(outer.min + vec2(AXIS_LEFT, AXIS_TOP), outer.max - vec2(AXIS_RIGHT, AXIS_BOTTOM));
    let painter = ui.painter_at(outer);
    painter.rect_filled(rect, 3.0, t.field);
    painter.rect_stroke(rect, 3.0, Stroke::new(1.0, t.border), egui::StrokeKind::Inside);

    if rect.width() > 16.0 && rect.height() > 12.0 {
        let wrap_w = (rect.width() - 16.0).max(40.0);
        let galley = painter.layout(message.to_string(), FontId::proportional(11.0), t.text_dim, wrap_w);
        let pos = pos2(rect.center().x - galley.size().x * 0.5, rect.center().y - galley.size().y * 0.5);
        painter.galley(pos, galley, Color32::TRANSPARENT);
    }
}
