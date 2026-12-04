//! Layer table state for the `4 layers` tab.

use crate::edit::History;
use crate::model::arch::{ArchGraph, Stage, StageKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortBy {
    Index,
    Params,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Embed,
    Block,
    FinalNorm,
    Head,
    Other,
}

#[derive(Debug, Clone)]
pub struct LayerRow {
    pub kind: LayerKind,
    pub index_label: String,
    pub label: String,
    pub type_label: String,
    pub dims: String,
    pub heads: String,
    pub ffn: String,
    pub params: usize,
    pub tensors: usize,
    pub dirty: usize,
    pub block: Option<usize>,
    pub first_tensor: Option<String>,
    pub note: Option<String>,
}

pub struct LayersView {
    pub rows: Vec<LayerRow>,
    pub cursor: usize,
    pub top: usize,
    pub sort: SortBy,
}

impl Default for LayersView {
    fn default() -> Self {
        Self::new()
    }
}

impl LayersView {
    pub fn new() -> Self {
        Self {
            rows: Vec::new(),
            cursor: 0,
            top: 0,
            sort: SortBy::Index,
        }
    }

    pub fn rebuild(&mut self, arch: &ArchGraph, history: &History) {
        let mut rows = Vec::new();

        if let Some(embed) = &arch.embed {
            rows.push(stage_row(LayerKind::Embed, "-", embed, history, None, None));
        }

        let mut block_rows: Vec<LayerRow> = arch
            .blocks
            .iter()
            .map(|block| {
                let hidden = block.stages.iter().find_map(|s| s.hidden());
                let heads = if block.has_attention() {
                    match (arch.dims.heads, arch.dims.kv_heads) {
                        (Some(heads), Some(kv)) => format!("{heads}/{kv}"),
                        (Some(heads), None) => heads.to_string(),
                        _ => "-".to_string(),
                    }
                } else {
                    "-".to_string()
                };
                let ffn = arch
                    .dims
                    .ffn
                    .or_else(|| {
                        block
                            .stages
                            .iter()
                            .find(|s| matches!(s.kind, StageKind::Mlp | StageKind::Moe))
                            .and_then(|s| s.mid_dim)
                    })
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "-".to_string());
                let dirty = block
                    .stages
                    .iter()
                    .flat_map(|s| &s.tensors)
                    .filter(|t| history.is_dirty(&t.name))
                    .count();
                LayerRow {
                    kind: LayerKind::Block,
                    index_label: block.index.to_string(),
                    label: block.group.clone(),
                    type_label: block.kind.label().to_string(),
                    dims: hidden
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "-".to_string()),
                    heads,
                    ffn,
                    params: block.params,
                    tensors: block.tensors,
                    dirty,
                    block: Some(block.index),
                    first_tensor: block.first_tensor().map(str::to_string),
                    note: None,
                }
            })
            .collect();
        if self.sort == SortBy::Params {
            block_rows.sort_by_key(|b| std::cmp::Reverse(b.params));
        }
        rows.extend(block_rows);

        if let Some(norm) = &arch.final_norm {
            rows.push(stage_row(
                LayerKind::FinalNorm,
                "-",
                norm,
                history,
                None,
                None,
            ));
        }
        if let Some(head) = &arch.head {
            let note = if arch.head_tied {
                Some("tied".to_string())
            } else {
                head.note.clone()
            };
            let mut row = stage_row(LayerKind::Head, "-", head, history, None, note);
            if row.first_tensor.is_none() {
                row.first_tensor = arch
                    .embed
                    .as_ref()
                    .and_then(|embed| embed.tensors.first())
                    .map(|tensor| tensor.name.clone());
            }
            rows.push(row);
        }
        if !arch.unknown_tensors.is_empty() {
            let dirty = arch
                .unknown_tensors
                .iter()
                .filter(|name| history.is_dirty(name))
                .count();
            rows.push(LayerRow {
                kind: LayerKind::Other,
                index_label: "-".to_string(),
                label: "other tensors".to_string(),
                type_label: "other".to_string(),
                dims: "-".to_string(),
                heads: "-".to_string(),
                ffn: "-".to_string(),
                params: arch.unknown_params,
                tensors: arch.unknown_tensors.len(),
                dirty,
                block: None,
                first_tensor: arch.unknown_tensors.first().cloned(),
                note: None,
            });
        }

        self.rows = rows;
        if self.rows.is_empty() {
            self.cursor = 0;
            self.top = 0;
        } else {
            self.cursor = self.cursor.min(self.rows.len() - 1);
            self.top = self.top.min(self.rows.len() - 1);
        }
    }

    pub fn current(&self) -> Option<&LayerRow> {
        self.rows.get(self.cursor)
    }

    pub fn move_by(&mut self, delta: isize) {
        if self.rows.is_empty() {
            return;
        }
        let next = self.cursor as isize + delta;
        self.cursor = next.clamp(0, self.rows.len() as isize - 1) as usize;
    }

    pub fn to_start(&mut self) {
        self.cursor = 0;
        self.top = 0;
    }

    pub fn to_end(&mut self) {
        if !self.rows.is_empty() {
            self.cursor = self.rows.len() - 1;
        }
    }

    pub fn toggle_sort(&mut self) {
        self.sort = match self.sort {
            SortBy::Index => SortBy::Params,
            SortBy::Params => SortBy::Index,
        };
    }
}

fn stage_row(
    kind: LayerKind,
    index_label: &str,
    stage: &Stage,
    history: &History,
    block: Option<usize>,
    note: Option<String>,
) -> LayerRow {
    let type_label = match kind {
        LayerKind::Embed => "embed",
        LayerKind::FinalNorm => "norm",
        LayerKind::Head => "head",
        LayerKind::Block => "block",
        LayerKind::Other => "other",
    };
    let dirty = stage
        .tensors
        .iter()
        .filter(|t| history.is_dirty(&t.name))
        .count();
    LayerRow {
        kind,
        index_label: index_label.to_string(),
        label: stage.group.clone(),
        type_label: type_label.to_string(),
        dims: stage.table_dims().unwrap_or_else(|| "-".to_string()),
        heads: "-".to_string(),
        ffn: "-".to_string(),
        params: stage.params,
        tensors: stage.tensors.len(),
        dirty,
        block,
        first_tensor: stage.tensors.first().map(|t| t.name.clone()),
        note,
    }
}
