//! Architecture graph rendering for the `5 graph` tab.
//!
//! The layout is deliberately simple: a left-to-right pipeline of nodes
//! (embed → blocks → final norm → head) and a vertical dataflow expansion of
//! the focused block with residual markers. All text is built as owned
//! `Line`s so the renderer can scroll it without a second layout pass.

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::UnicodeWidthStr;

use crate::model::arch::{
    fmt_params, ArchGraph, Block, BlockKind, GraphNode, GraphNodeKind, Stage, StageKind,
};

use super::render::{ACCENT, ACCENT_BG, DIM, DIRTY, OK};

/// State for the graph tab.
#[derive(Default)]
pub struct GraphView {
    /// Index into `ArchGraph::pipeline()`.
    pub focus: usize,
    /// Compact one-line pipeline boxes.
    pub compact: bool,
    /// Vertical scroll offset for the detail pane.
    pub top: usize,
}

impl GraphView {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn move_by(&mut self, delta: isize, len: usize) {
        if len == 0 {
            self.focus = 0;
            return;
        }
        let next = self.focus as isize + delta;
        self.focus = next.clamp(0, len as isize - 1) as usize;
        self.top = 0;
    }

    pub fn to_start(&mut self) {
        self.focus = 0;
        self.top = 0;
    }

    pub fn to_end(&mut self, len: usize) {
        self.focus = len.saturating_sub(1);
        self.top = 0;
    }

    pub fn set_compact(&mut self, compact: bool) {
        self.compact = compact;
        self.top = 0;
    }

    pub fn scroll(&mut self, delta: isize) {
        let next = self.top as isize + delta;
        self.top = next.max(0) as usize;
    }
}

/// Render the high-level pipeline plus a legend.
pub fn pipeline_lines(arch: &ArchGraph, view: &GraphView, width: usize) -> Vec<Line<'static>> {
    let nodes = arch.pipeline();
    if nodes.is_empty() {
        return vec![Line::from(Span::styled(
            "no architecture information",
            Style::default().fg(DIM),
        ))];
    }
    if width < 20 {
        return vec![Line::from(Span::styled(
            "widen the terminal to show the graph",
            Style::default().fg(DIM),
        ))];
    }

    let box_w = if view.compact { 11 } else { 14 };
    let gap = 3;
    let all_items = ((width + gap) / (box_w + gap)).max(1);
    let max_nodes = if nodes.len() > all_items {
        // Reserve room for one ellipsis box.
        ((width.saturating_sub(5)) / (box_w + gap)).max(1)
    } else {
        all_items
    };
    let display = fit_nodes(&nodes, view.focus, max_nodes);

    let mut rows: Vec<Vec<Span<'static>>> = vec![Vec::new(); 4];
    for (i, item) in display.iter().enumerate() {
        if i > 0 {
            for (row_index, row) in rows.iter_mut().enumerate() {
                let text = if row_index == 1 { "─▶ " } else { "   " };
                row.push(Span::styled(text.to_string(), Style::default().fg(DIM)));
            }
        }
        match item {
            Display::Node(index) => {
                let node = &nodes[*index];
                let focused = *index == view.focus;
                let style = node_style(node, focused);
                let lines = if view.compact {
                    compact_box(node, box_w)
                } else {
                    node_box(node, box_w)
                };
                for (row, text) in rows.iter_mut().zip(lines) {
                    row.push(Span::styled(text, style));
                }
            }
            Display::Ellipsis => {
                let lines = if view.compact {
                    compact_box(
                        &GraphNode {
                            kind: GraphNodeKind::Block,
                            label: "…".to_string(),
                            subtitle: String::new(),
                            block: None,
                            tensor: None,
                        },
                        5,
                    )
                } else {
                    node_box(
                        &GraphNode {
                            kind: GraphNodeKind::Block,
                            label: "…".to_string(),
                            subtitle: String::new(),
                            block: None,
                            tensor: None,
                        },
                        5,
                    )
                };
                for (row, text) in rows.iter_mut().zip(lines) {
                    row.push(Span::styled(text, Style::default().fg(DIM)));
                }
            }
        }
    }

    let mut lines: Vec<Line<'static>> = if view.compact {
        let row = rows.into_iter().nth(1).unwrap_or_default();
        vec![Line::from(row)]
    } else {
        rows.into_iter().map(Line::from).collect()
    };
    lines.push(Line::from(vec![
        Span::styled("  ──▶ forward", Style::default().fg(DIM)),
        Span::styled("   ↺ residual", Style::default().fg(OK)),
        Span::styled(
            if arch.head_tied {
                "   ┄ tied embed↔head"
            } else {
                ""
            },
            Style::default().fg(DIM),
        ),
    ]));
    lines
}

/// Render the focused node: block dataflow or a stage's tensors.
pub fn detail_lines(arch: &ArchGraph, view: &GraphView, width: usize) -> Vec<Line<'static>> {
    let nodes = arch.pipeline();
    let Some(node) = nodes.get(view.focus) else {
        return vec![Line::from(Span::styled(
            "no architecture information",
            Style::default().fg(DIM),
        ))];
    };
    let mut lines = Vec::new();
    match node.kind {
        GraphNodeKind::Block => {
            if let Some(block) = node.block.and_then(|index| arch.block(index)) {
                lines.push(styled_section_line(
                    &format!("block {} · {}", block.index, block.kind.label()),
                    width,
                    block_style(block),
                ));
                lines.extend(block_lines(block, width));
            }
        }
        GraphNodeKind::Embed | GraphNodeKind::FinalNorm | GraphNodeKind::Head => {
            let stage = match node.kind {
                GraphNodeKind::Embed => arch.embed.as_ref(),
                GraphNodeKind::FinalNorm => arch.final_norm.as_ref(),
                GraphNodeKind::Head => arch.head.as_ref(),
                GraphNodeKind::Block => None,
            };
            if let Some(stage) = stage {
                lines.push(section_line(
                    &format!("{} · {}", stage.kind.label(), stage.group),
                    width,
                ));
                lines.extend(stage_lines(stage, width));
            }
        }
    }
    if !arch.warnings.is_empty() {
        lines.push(Line::from(""));
        for warning in arch.warnings.iter().take(3) {
            lines.push(Line::from(Span::styled(
                clip(&format!("  ⚠ {warning}"), width),
                Style::default().fg(DIRTY),
            )));
        }
    }
    lines
}

/// One-line dimension summary for the bottom of the graph tab.
pub fn footer_lines(arch: &ArchGraph, width: usize) -> Vec<Line<'static>> {
    let mut text = arch.dims_summary();
    if arch.head_tied {
        text.push_str(" · tied embeddings");
    }
    vec![Line::from(Span::styled(
        clip(&text, width),
        Style::default().fg(DIM),
    ))]
}

// ------------------------------------------------------------------ layout

enum Display {
    Node(usize),
    Ellipsis,
}

fn fit_nodes(nodes: &[GraphNode], focus: usize, max_nodes: usize) -> Vec<Display> {
    let len = nodes.len();
    if len == 0 {
        return Vec::new();
    }
    let focus = focus.min(len - 1);
    if max_nodes >= len {
        return (0..len).map(Display::Node).collect();
    }
    if max_nodes <= 1 {
        return vec![Display::Node(focus)];
    }
    if max_nodes == 2 {
        return dedup(vec![Display::Node(focus), Display::Node(len - 1)]);
    }

    let last_block = nodes.iter().rposition(|n| n.kind == GraphNodeKind::Block);
    let first_block = nodes.iter().position(|n| n.kind == GraphNodeKind::Block);

    let mut essential = vec![0usize, focus, len - 1];
    if len >= 2 {
        essential.push(len - 2);
    }
    if let Some(index) = last_block {
        essential.push(index);
    }
    essential.sort_unstable();
    essential.dedup();
    if essential.len() > max_nodes {
        essential = vec![0, focus, len - 1];
        if max_nodes >= 4 && len >= 2 {
            essential.push(len - 2);
        }
        if max_nodes >= 5 {
            if let Some(index) = last_block {
                essential.push(index);
            }
        }
        essential.sort_unstable();
        essential.dedup();
    }

    let mut keep = essential;
    if keep.len() < max_nodes {
        if let Some(index) = first_block {
            add_index(&mut keep, index, len);
        }
    }
    if keep.len() < max_nodes && focus > 0 {
        add_index(&mut keep, focus - 1, len);
    }
    if keep.len() < max_nodes && focus + 1 < len {
        add_index(&mut keep, focus + 1, len);
    }
    if keep.len() < max_nodes {
        for (i, node) in nodes.iter().enumerate() {
            if keep.len() >= max_nodes {
                break;
            }
            if node.kind == GraphNodeKind::Block {
                add_index(&mut keep, i, len);
            }
        }
    }
    if keep.len() < max_nodes {
        for i in 0..len {
            if keep.len() >= max_nodes {
                break;
            }
            add_index(&mut keep, i, len);
        }
    }

    let protected = [0, focus, len - 1, len.saturating_sub(2)];
    while keep.len() > max_nodes {
        if let Some(position) = keep.iter().rposition(|i| !protected.contains(i)) {
            keep.remove(position);
        } else {
            break;
        }
    }
    keep.sort_unstable();

    let mut out = Vec::new();
    let mut previous: Option<usize> = None;
    for index in keep {
        if let Some(previous) = previous {
            if index > previous + 1 {
                out.push(Display::Ellipsis);
            }
        }
        out.push(Display::Node(index));
        previous = Some(index);
    }
    out
}

fn add_index(keep: &mut Vec<usize>, index: usize, len: usize) {
    if index < len && !keep.contains(&index) {
        keep.push(index);
    }
}

fn dedup(mut items: Vec<Display>) -> Vec<Display> {
    dedup_nodes(&mut items);
    items
}

fn dedup_nodes(items: &mut Vec<Display>) {
    let mut seen = Vec::new();
    items.retain(|item| match item {
        Display::Node(index) => {
            if seen.contains(index) {
                false
            } else {
                seen.push(*index);
                true
            }
        }
        Display::Ellipsis => true,
    });
    // Remove duplicate ellipses and leading/trailing ellipses.
    let mut last_ellipsis = false;
    items.retain(|item| {
        let is_ellipsis = matches!(item, Display::Ellipsis);
        let keep = !(is_ellipsis && last_ellipsis);
        last_ellipsis = is_ellipsis;
        keep
    });
    if matches!(items.first(), Some(Display::Ellipsis)) {
        items.remove(0);
    }
    if matches!(items.last(), Some(Display::Ellipsis)) {
        items.pop();
    }
}

fn node_box(node: &GraphNode, width: usize) -> [String; 4] {
    let inner = width.saturating_sub(2);
    [
        format!("╭{}╮", "─".repeat(inner)),
        format!("│{}│", pad(&node.label, inner)),
        format!("│{}│", pad(&node.subtitle, inner)),
        format!("╰{}╯", "─".repeat(inner)),
    ]
}

fn compact_box(node: &GraphNode, width: usize) -> [String; 4] {
    let text = pad(&node.label, width.saturating_sub(2));
    [
        " ".repeat(width),
        format!("▐{text}▌"),
        " ".repeat(width),
        " ".repeat(width),
    ]
}

fn pad(text: &str, width: usize) -> String {
    let text = clip(text, width);
    let used = text.width();
    format!("{text}{}", " ".repeat(width.saturating_sub(used)))
}

fn clip(text: &str, width: usize) -> String {
    use unicode_width::UnicodeWidthChar;
    if width == 0 || text.width() <= width {
        return text.to_string();
    }
    let mut out = String::new();
    let mut used = 0usize;
    for ch in text.chars() {
        let w = ch.width().unwrap_or(0);
        if used + w + 1 > width {
            break;
        }
        out.push(ch);
        used += w;
    }
    out.push('…');
    out
}

// ------------------------------------------------------------------ styles

fn node_style(node: &GraphNode, focused: bool) -> Style {
    if focused {
        return Style::default()
            .bg(ACCENT_BG)
            .fg(ACCENT)
            .add_modifier(Modifier::BOLD);
    }
    match node.kind {
        GraphNodeKind::Embed | GraphNodeKind::FinalNorm | GraphNodeKind::Head => {
            Style::default().fg(ACCENT)
        }
        GraphNodeKind::Block => Style::default().fg(Color::Rgb(200, 200, 210)),
    }
}

fn stage_style(kind: StageKind) -> Style {
    let color = match kind {
        StageKind::Attention => Color::Rgb(120, 190, 255),
        StageKind::Ssm => Color::Rgb(150, 230, 170),
        StageKind::Mlp | StageKind::Moe => Color::Rgb(255, 200, 90),
        StageKind::PreNorm | StageKind::PostNorm | StageKind::FinalNorm => DIM,
        StageKind::Embed | StageKind::Head => ACCENT,
        StageKind::Other => DIM,
    };
    Style::default().fg(color)
}

fn block_style(block: &Block) -> Style {
    let color = match block.kind {
        BlockKind::Attention => Color::Rgb(120, 190, 255),
        BlockKind::Hybrid => Color::Rgb(210, 160, 255),
        BlockKind::Mamba => Color::Rgb(150, 230, 170),
        BlockKind::Moe => Color::Rgb(255, 200, 90),
        BlockKind::Mlp => Color::Rgb(200, 200, 210),
        BlockKind::Unknown => DIM,
    };
    Style::default().fg(color)
}

// ------------------------------------------------------------------ detail

fn section_line(title: &str, width: usize) -> Line<'static> {
    styled_section_line(
        title,
        width,
        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
    )
}

fn styled_section_line(title: &str, width: usize, style: Style) -> Line<'static> {
    let text = format!("── {title} ");
    let text = clip(&text, width);
    Line::from(Span::styled(text, style.add_modifier(Modifier::BOLD)))
}

fn block_lines(block: &Block, width: usize) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    let mut first = true;
    let mut i = 0;
    while i < block.stages.len() {
        if block.stages[i].parallel {
            let start = i;
            while i < block.stages.len() && block.stages[i].parallel {
                i += 1;
            }
            let branches = &block.stages[start..i];
            for (j, stage) in branches.iter().enumerate() {
                let branch = if j + 1 == branches.len() {
                    "└─▶"
                } else {
                    "├─▶"
                };
                let prefix = if first { "x ─" } else { "  " };
                lines.push(stage_line(&format!("{prefix}{branch} "), stage, width));
                first = false;
            }
        } else {
            let stage = &block.stages[i];
            let prefix = if first { "x ─▶ " } else { "  ─▶ " };
            lines.push(stage_line(prefix, stage, width));
            first = false;
            i += 1;
        }
    }
    if lines.is_empty() {
        lines.push(Line::from(Span::styled(
            "  (no recognized stages)",
            Style::default().fg(DIM),
        )));
    }
    lines
}

fn stage_line(prefix: &str, stage: &Stage, width: usize) -> Line<'static> {
    let detail = clip(&format!("{prefix}{}", stage.detail()), width);
    let mut spans = vec![Span::styled(detail, stage_style(stage.kind))];
    if stage.residual {
        let used = spans.first().map(|s| s.content.width()).unwrap_or(0);
        if used + 13 <= width {
            spans.push(Span::styled("  ↺ residual", Style::default().fg(OK)));
        }
    }
    Line::from(spans)
}

fn stage_lines(stage: &Stage, width: usize) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    lines.push(Line::from(Span::styled(
        clip(&format!("  {}", stage.detail()), width),
        stage_style(stage.kind),
    )));
    for tensor in &stage.tensors {
        let text = format!(
            "    {}  [{}]  {}  {}",
            tensor.label,
            tensor.shape_str(),
            tensor.dtype,
            fmt_params(tensor.numel)
        );
        lines.push(Line::from(Span::styled(
            clip(&text, width),
            Style::default().fg(Color::Rgb(200, 200, 210)),
        )));
    }
    if let Some(note) = &stage.note {
        lines.push(Line::from(Span::styled(
            clip(&format!("  {note}"), width),
            Style::default().fg(DIM),
        )));
    }
    lines
}
