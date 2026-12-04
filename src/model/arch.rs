//! Inferred architecture graph built from tensor names and `config.json`.
//!
//! safetensors stores tensors, not a computation graph. This module
//! reconstructs the standard forward pass for common decoder families
//! (llama/qwen/mistral/gpt2, Falcon-H1 style hybrid attention + Mamba, and
//! Mixtral style MoE) so the TUI can show dimensions and dataflow. Anything
//! it does not recognize is kept as an "other" tensor rather than dropped.

use serde_json::Value;

use super::safetensors::TensorMeta;
use super::{group_by_layer, relative_label, ModelIndex};

/// Semantic role of a single tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Embed,
    Norm,
    QProj,
    KProj,
    VProj,
    OProj,
    QkvProj,
    SsmIn,
    SsmConv,
    SsmOut,
    SsmParam,
    MlpGate,
    MlpUp,
    MlpDown,
    Router,
    Expert,
    Head,
    Other,
}

impl Role {
    /// Short label used in dense graph detail lines.
    pub fn tag(self) -> &'static str {
        match self {
            Role::Embed => "embed",
            Role::Norm => "norm",
            Role::QProj => "q",
            Role::KProj => "k",
            Role::VProj => "v",
            Role::OProj => "o",
            Role::QkvProj => "qkv",
            Role::SsmIn => "in",
            Role::SsmConv => "conv",
            Role::SsmOut => "out",
            Role::SsmParam => "ssm",
            Role::MlpGate => "gate",
            Role::MlpUp => "up",
            Role::MlpDown => "down",
            Role::Router => "router",
            Role::Expert => "expert",
            Role::Head => "head",
            Role::Other => "other",
        }
    }
}

/// Kind of a stage inside a block (or a top-level embed/head node).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageKind {
    Embed,
    PreNorm,
    PostNorm,
    FinalNorm,
    Attention,
    Ssm,
    Mlp,
    Moe,
    Head,
    Other,
}

impl StageKind {
    /// Human-readable stage label.
    pub fn label(self) -> &'static str {
        match self {
            StageKind::Embed => "embed",
            StageKind::PreNorm | StageKind::PostNorm => "norm",
            StageKind::FinalNorm => "final norm",
            StageKind::Attention => "attn",
            StageKind::Ssm => "ssm",
            StageKind::Mlp => "mlp",
            StageKind::Moe => "moe",
            StageKind::Head => "head",
            StageKind::Other => "other",
        }
    }
}

/// Kind of a transformer block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockKind {
    Attention,
    Mamba,
    Hybrid,
    Moe,
    Mlp,
    Unknown,
}

impl BlockKind {
    /// Human-readable block label.
    pub fn label(self) -> &'static str {
        match self {
            BlockKind::Attention => "attention",
            BlockKind::Mamba => "mamba",
            BlockKind::Hybrid => "hybrid",
            BlockKind::Moe => "moe",
            BlockKind::Mlp => "mlp",
            BlockKind::Unknown => "unknown",
        }
    }
}

/// Model-wide dimensions recovered from config and/or tensor shapes.
#[derive(Debug, Clone, Copy, Default)]
pub struct Dims {
    pub hidden: Option<usize>,
    pub heads: Option<usize>,
    pub kv_heads: Option<usize>,
    pub head_dim: Option<usize>,
    pub ffn: Option<usize>,
    pub vocab: Option<usize>,
    pub d_state: Option<usize>,
    pub layers: Option<usize>,
}

/// One tensor with its inferred role and semantic input/output widths.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// Name relative to its enclosing group.
    pub label: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub numel: usize,
    pub in_dim: Option<usize>,
    pub out_dim: Option<usize>,
    pub role: Role,
}

impl TensorInfo {
    /// `[4096×4096]` style shape label.
    pub fn shape_str(&self) -> String {
        if self.shape.is_empty() {
            "scalar".to_string()
        } else {
            self.shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("×")
        }
    }
}

/// A logical operation inside a block, holding one or more tensors.
#[derive(Debug, Clone)]
pub struct Stage {
    pub kind: StageKind,
    /// Group the stage belongs to (`model.layers.0`, `model.embed_tokens`, ...).
    pub group: String,
    pub label: String,
    pub tensors: Vec<TensorInfo>,
    pub in_dim: Option<usize>,
    pub out_dim: Option<usize>,
    pub mid_dim: Option<usize>,
    pub params: usize,
    /// Part of a parallel branch group (Falcon-H1 attention + Mamba).
    pub parallel: bool,
    /// A residual add follows this stage.
    pub residual: bool,
    pub note: Option<String>,
}

impl Stage {
    fn new(kind: StageKind, group: &str, label: String) -> Self {
        Self {
            kind,
            group: group.to_string(),
            label,
            tensors: Vec::new(),
            in_dim: None,
            out_dim: None,
            mid_dim: None,
            params: 0,
            parallel: false,
            residual: false,
            note: None,
        }
    }

    /// Best single width to summarise the stage.
    pub fn hidden(&self) -> Option<usize> {
        self.in_dim.or(self.out_dim).or(self.mid_dim)
    }

    /// One-line summary used by the layer tree.
    pub fn summary(&self) -> String {
        let mut parts = vec![self.kind.label().to_string()];
        if let Some(d) = self.dim_label() {
            parts.push(d);
        }
        parts.push(fmt_params(self.params));
        parts.join(" · ")
    }

    /// Dimension label used by the layer table (`512`, `32768×512`, `512→768→512`).
    pub fn table_dims(&self) -> Option<String> {
        match self.kind {
            StageKind::Embed => match (self.in_dim, self.out_dim) {
                (Some(vocab), Some(hidden)) => Some(format!("{vocab}×{hidden}")),
                _ => self.dim_label(),
            },
            _ => self.dim_label(),
        }
    }

    fn dim_label(&self) -> Option<String> {
        let pair = || match (self.in_dim, self.out_dim) {
            (Some(a), Some(b)) => Some(format!("{a}→{b}")),
            (Some(a), None) => Some(format!("{a}→?")),
            (None, Some(b)) => Some(format!("?→{b}")),
            (None, None) => None,
        };
        match self.kind {
            StageKind::Embed | StageKind::Head => pair(),
            StageKind::PreNorm | StageKind::PostNorm | StageKind::FinalNorm => {
                self.hidden().map(|h| h.to_string())
            }
            StageKind::Attention | StageKind::Ssm | StageKind::Moe => pair(),
            StageKind::Mlp => Some(format!(
                "{}→{}→{}",
                fmt_opt(self.in_dim),
                fmt_opt(self.mid_dim),
                fmt_opt(self.out_dim)
            )),
            StageKind::Other => None,
        }
    }

    /// Detailed graph line, e.g. `self_attn q 512→512 · k 128→512`.
    pub fn detail(&self) -> String {
        match self.kind {
            StageKind::Embed => format!("{} {}", self.label, pair_label(self.in_dim, self.out_dim)),
            StageKind::FinalNorm | StageKind::PreNorm | StageKind::PostNorm => {
                format!("{} {}", self.label, fmt_opt(self.hidden()))
            }
            StageKind::Attention => {
                let mut parts: Vec<(u8, String)> = self
                    .tensors
                    .iter()
                    .filter(|t| {
                        matches!(
                            t.role,
                            Role::QProj | Role::KProj | Role::VProj | Role::OProj | Role::QkvProj
                        )
                    })
                    .map(|t| {
                        let rank = match t.role {
                            Role::QkvProj => 0,
                            Role::QProj => 1,
                            Role::KProj => 2,
                            Role::VProj => 3,
                            Role::OProj => 4,
                            _ => 5,
                        };
                        (
                            rank,
                            format!("{} {}", t.role.tag(), pair_label(t.in_dim, t.out_dim)),
                        )
                    })
                    .collect();
                parts.sort_by_key(|(rank, _)| *rank);
                let parts: Vec<String> = parts.into_iter().map(|(_, text)| text).collect();
                if parts.is_empty() {
                    format!("{} {}", self.label, pair_label(self.in_dim, self.out_dim))
                } else {
                    format!("{} {}", self.label, parts.join(" · "))
                }
            }
            StageKind::Ssm => {
                let mut parts = Vec::new();
                if let Some(t) = self.tensors.iter().find(|t| t.role == Role::SsmIn) {
                    parts.push(format!("in {}", pair_label(t.in_dim, t.out_dim)));
                }
                if let Some(t) = self
                    .tensors
                    .iter()
                    .find(|t| t.role == Role::SsmConv && t.shape.len() >= 3)
                    .or_else(|| self.tensors.iter().find(|t| t.role == Role::SsmConv))
                {
                    let out = t.shape.first().copied();
                    let kernel = t.shape.last().copied();
                    parts.push(match (out, kernel) {
                        (Some(out), Some(kernel)) => format!("conv {out}×{kernel}"),
                        (Some(out), None) => format!("conv {out}"),
                        _ => "conv".to_string(),
                    });
                }
                if let Some(t) = self.tensors.iter().find(|t| t.role == Role::SsmOut) {
                    parts.push(format!("out {}", pair_label(t.in_dim, t.out_dim)));
                }
                let body = parts.join(" · ");
                let mut out = if body.is_empty() {
                    format!("{} {}", self.label, pair_label(self.in_dim, self.out_dim))
                } else {
                    format!("{} {}", self.label, body)
                };
                if let Some(note) = &self.note {
                    out.push_str(" · ");
                    out.push_str(note);
                }
                out
            }
            StageKind::Mlp => {
                let mut out = format!(
                    "{} {}→{}→{}",
                    self.label,
                    fmt_opt(self.in_dim),
                    fmt_opt(self.mid_dim),
                    fmt_opt(self.out_dim)
                );
                if let Some(note) = &self.note {
                    out.push_str(" · ");
                    out.push_str(note);
                }
                out
            }
            StageKind::Moe => {
                let mut out = format!(
                    "{} {}→{}→{}",
                    self.label,
                    fmt_opt(self.in_dim),
                    fmt_opt(self.mid_dim),
                    fmt_opt(self.out_dim)
                );
                if let Some(note) = &self.note {
                    out.push_str(" · ");
                    out.push_str(note);
                }
                out
            }
            StageKind::Head => {
                if self.tensors.is_empty() {
                    format!("{} (tied)", self.label)
                } else {
                    format!("{} {}", self.label, pair_label(self.in_dim, self.out_dim))
                }
            }
            StageKind::Other => format!("{} · {} tensors", self.label, self.tensors.len()),
        }
    }
}

/// One transformer block: ordered stages plus residual markers.
#[derive(Debug, Clone)]
pub struct Block {
    /// Actual layer number from the tensor names.
    pub index: usize,
    pub group: String,
    pub kind: BlockKind,
    pub stages: Vec<Stage>,
    pub params: usize,
    pub tensors: usize,
    pub warnings: Vec<String>,
}

impl Block {
    pub fn has_attention(&self) -> bool {
        self.stages.iter().any(|s| s.kind == StageKind::Attention)
    }

    pub fn has_ssm(&self) -> bool {
        self.stages.iter().any(|s| s.kind == StageKind::Ssm)
    }

    pub fn has_moe(&self) -> bool {
        self.stages.iter().any(|s| s.kind == StageKind::Moe)
    }

    /// First tensor in the block, used to jump from a table/graph row.
    pub fn first_tensor(&self) -> Option<&str> {
        self.stages
            .iter()
            .flat_map(|s| &s.tensors)
            .next()
            .map(|t| t.name.as_str())
    }

    /// `hybrid · 512h · 7.9M` summary for the layer tree.
    pub fn summary(&self) -> String {
        let mut parts = vec![self.kind.label().to_string()];
        if let Some(h) = self.stages.iter().find_map(|s| s.hidden()) {
            parts.push(format!("{h}h"));
        }
        parts.push(fmt_params(self.params));
        parts.join(" · ")
    }
}

/// Top-level node in the architecture graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphNodeKind {
    Embed,
    Block,
    FinalNorm,
    Head,
}

/// A node in the high-level pipeline shown by the graph tab.
#[derive(Debug, Clone)]
pub struct GraphNode {
    pub kind: GraphNodeKind,
    pub label: String,
    pub subtitle: String,
    pub block: Option<usize>,
    /// First tensor behind this node, if any.
    pub tensor: Option<String>,
}

/// Whole-model inferred architecture.
#[derive(Debug, Clone)]
pub struct ArchGraph {
    pub family: String,
    pub dims: Dims,
    pub embed: Option<Stage>,
    pub blocks: Vec<Block>,
    pub final_norm: Option<Stage>,
    pub head: Option<Stage>,
    pub head_tied: bool,
    pub total_params: usize,
    pub total_tensors: usize,
    pub unknown_tensors: Vec<String>,
    pub unknown_params: usize,
    pub warnings: Vec<String>,
}

impl ArchGraph {
    pub fn block(&self, index: usize) -> Option<&Block> {
        self.blocks.iter().find(|b| b.index == index)
    }

    /// Every stage in the model, including embed/final norm/head.
    pub fn all_stages(&self) -> impl Iterator<Item = &Stage> {
        self.embed
            .iter()
            .chain(self.blocks.iter().flat_map(|b| b.stages.iter()))
            .chain(self.final_norm.iter())
            .chain(self.head.iter())
    }

    /// High-level pipeline nodes in forward order.
    pub fn pipeline(&self) -> Vec<GraphNode> {
        let mut out = Vec::new();
        let embed_tensor = self
            .embed
            .as_ref()
            .and_then(|s| s.tensors.first())
            .map(|t| t.name.clone());
        if let Some(e) = &self.embed {
            let subtitle = match (e.in_dim, e.out_dim) {
                (Some(vocab), Some(hidden)) => format!("{vocab}×{hidden}"),
                _ => pair_label(e.in_dim, e.out_dim),
            };
            out.push(GraphNode {
                kind: GraphNodeKind::Embed,
                label: e.label.clone(),
                subtitle,
                block: None,
                tensor: e.tensors.first().map(|t| t.name.clone()),
            });
        }
        for b in &self.blocks {
            let hidden = b.stages.iter().find_map(|s| s.hidden());
            out.push(GraphNode {
                kind: GraphNodeKind::Block,
                label: format!("B{} {}", b.index, b.kind.label()),
                subtitle: match hidden {
                    Some(hidden) => format!("{hidden}h · {}", fmt_params(b.params)),
                    None => fmt_params(b.params),
                },
                block: Some(b.index),
                tensor: b.first_tensor().map(str::to_string),
            });
        }
        if let Some(n) = &self.final_norm {
            out.push(GraphNode {
                kind: GraphNodeKind::FinalNorm,
                label: "final norm".to_string(),
                subtitle: fmt_opt(n.hidden()),
                block: None,
                tensor: n.tensors.first().map(|t| t.name.clone()),
            });
        }
        if let Some(h) = &self.head {
            out.push(GraphNode {
                kind: GraphNodeKind::Head,
                label: h.label.clone(),
                subtitle: if self.head_tied {
                    "tied".to_string()
                } else {
                    pair_label(h.in_dim, h.out_dim)
                },
                block: None,
                tensor: h
                    .tensors
                    .first()
                    .map(|t| t.name.clone())
                    .or_else(|| embed_tensor.clone()),
            });
        }
        out
    }

    /// Compact dimension footer for the graph tab.
    pub fn dims_summary(&self) -> String {
        let mut parts = Vec::new();
        if let Some(h) = self.dims.hidden {
            parts.push(format!("hidden {h}"));
        }
        if let Some(h) = self.dims.heads {
            let kv = self
                .dims
                .kv_heads
                .map(|k| format!("/{k}"))
                .unwrap_or_default();
            parts.push(format!("heads {h}{kv}"));
        }
        if let Some(d) = self.dims.head_dim {
            parts.push(format!("head_dim {d}"));
        }
        if let Some(f) = self.dims.ffn {
            parts.push(format!("ffn {f}"));
        }
        if let Some(d) = self.dims.d_state {
            parts.push(format!("d_state {d}"));
        }
        if let Some(v) = self.dims.vocab {
            parts.push(format!("vocab {v}"));
        }
        parts.push(format!("params {}", fmt_params(self.total_params)));
        parts.join(" · ")
    }
}

/// Build the inferred architecture for `index`.
pub fn build_arch(index: &ModelIndex) -> ArchGraph {
    let config = &index.config;
    let mut warnings = Vec::new();
    let family = family_name(index);

    let mut dims = Dims {
        hidden: cfg_usize(config, &["hidden_size", "d_model", "n_embd", "dim"]),
        heads: cfg_usize(config, &["num_attention_heads", "n_head", "num_heads"]),
        kv_heads: cfg_usize(config, &["num_key_value_heads", "num_kv_heads"]),
        head_dim: cfg_usize(config, &["head_dim"]),
        ffn: cfg_usize(config, &["intermediate_size", "ffn_dim", "n_inner"]),
        vocab: cfg_usize(config, &["vocab_size"]),
        d_state: cfg_usize(config, &["mamba_d_state", "ssm_state_size"]),
        layers: cfg_usize(config, &["num_hidden_layers", "n_layer", "num_layers"]),
    };
    if dims.kv_heads.is_none() {
        dims.kv_heads = dims.heads;
    }
    if dims.head_dim.is_none() {
        if let (Some(hidden), Some(heads)) = (dims.hidden, dims.heads) {
            dims.head_dim = hidden.checked_div(heads);
        }
    }

    let groups = group_by_layer(&index.names());
    let mut blocks = Vec::new();
    let mut embed = None;
    let mut final_norm = None;
    let mut head = None;
    let mut unknown_tensors = Vec::new();
    let mut unknown_params = 0usize;

    for (group, members) in &groups {
        let metas: Vec<&TensorMeta> = members.iter().filter_map(|n| index.meta(n)).collect();
        if metas.is_empty() {
            continue;
        }
        if let Some(layer) = layer_index(group) {
            blocks.push(build_block(layer, group, &metas, &dims));
        } else {
            let stage = build_non_block(group, &metas, &dims);
            match stage.kind {
                StageKind::Embed => merge_stage(&mut embed, stage),
                StageKind::FinalNorm => merge_stage(&mut final_norm, stage),
                StageKind::Head => merge_stage(&mut head, stage),
                _ => {
                    for t in &stage.tensors {
                        unknown_tensors.push(t.name.clone());
                        unknown_params += t.numel;
                    }
                }
            }
        }
    }

    blocks.sort_by_key(|b| b.index);
    for window in blocks.windows(2) {
        if window[0].index == window[1].index {
            warnings.push(format!("duplicate layer index {}", window[0].index));
        }
    }
    for block in &blocks {
        for warning in &block.warnings {
            warnings.push(format!("{}: {warning}", block.group));
        }
    }

    let observed_hidden = blocks
        .iter()
        .flat_map(|b| b.stages.iter())
        .find(|s| matches!(s.kind, StageKind::PreNorm | StageKind::PostNorm))
        .and_then(Stage::hidden)
        .or_else(|| {
            blocks
                .iter()
                .flat_map(|b| b.stages.iter())
                .find(|s| matches!(s.kind, StageKind::Attention | StageKind::Ssm))
                .and_then(Stage::hidden)
        })
        .or_else(|| embed.as_ref().and_then(|s| s.out_dim));
    if let (Some(cfg), Some(obs)) = (dims.hidden, observed_hidden) {
        if cfg != obs {
            warnings.push(format!("config hidden_size {cfg} != observed {obs}"));
        }
    }
    if dims.hidden.is_none() {
        dims.hidden = observed_hidden;
    }

    let observed_ffn = blocks
        .iter()
        .flat_map(|b| b.stages.iter())
        .find(|s| s.kind == StageKind::Mlp)
        .and_then(|s| s.mid_dim)
        .or_else(|| {
            blocks
                .iter()
                .flat_map(|b| b.stages.iter())
                .find(|s| s.kind == StageKind::Moe)
                .and_then(|s| s.mid_dim)
        });
    if let (Some(cfg), Some(obs)) = (dims.ffn, observed_ffn) {
        if cfg != obs {
            warnings.push(format!("config intermediate_size {cfg} != observed {obs}"));
        }
    }
    if dims.ffn.is_none() {
        dims.ffn = observed_ffn;
    }

    if dims.vocab.is_none() {
        dims.vocab = embed
            .as_ref()
            .and_then(|s| s.in_dim)
            .or_else(|| head.as_ref().and_then(|s| s.out_dim));
    }
    if dims.head_dim.is_none() {
        if let (Some(hidden), Some(heads)) = (dims.hidden, dims.heads) {
            dims.head_dim = hidden.checked_div(heads);
        }
    }
    if dims.heads.is_none() {
        if let (Some(hidden), Some(head_dim)) = (dims.hidden, dims.head_dim) {
            dims.heads = hidden.checked_div(head_dim);
        }
    }
    if dims.layers.is_none() {
        dims.layers = Some(blocks.len());
    }

    let tie = cfg_bool(config, &["tie_word_embeddings"]);
    let mut head_tied = false;
    if let Some(h) = head.as_mut() {
        if tie == Some(true) {
            head_tied = true;
            h.note = Some("tied to embed_tokens".to_string());
        }
    }
    if head.is_none() {
        if let Some(e) = &embed {
            let assume_tied = tie.unwrap_or(true);
            if assume_tied {
                let mut h = Stage::new(StageKind::Head, "lm_head", "lm_head".to_string());
                h.in_dim = e.out_dim.or(dims.hidden);
                h.out_dim = e.in_dim.or(dims.vocab);
                h.note = Some("tied to embed_tokens".to_string());
                head = Some(h);
                head_tied = true;
                if tie.is_none() {
                    warnings.push(
                        "no lm_head tensor and no tie_word_embeddings flag; assuming tied embeddings"
                            .to_string(),
                    );
                }
            } else {
                warnings
                    .push("no lm_head tensor found and tie_word_embeddings is false".to_string());
            }
        }
    }

    ArchGraph {
        family,
        dims,
        embed,
        blocks,
        final_norm,
        head,
        head_tied,
        total_params: index.tensors.iter().map(|t| t.numel()).sum(),
        total_tensors: index.tensors.len(),
        unknown_tensors,
        unknown_params,
        warnings,
    }
}

fn family_name(index: &ModelIndex) -> String {
    if index.arch != "unknown" && !index.arch.is_empty() {
        return index.arch.clone();
    }
    index.config["architectures"]
        .as_array()
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_string()
}

fn cfg_usize(config: &Value, keys: &[&str]) -> Option<usize> {
    fn get(config: &Value, key: &str) -> Option<usize> {
        match config.get(key) {
            Some(Value::Number(n)) => n
                .as_u64()
                .map(|v| v as usize)
                .or_else(|| n.as_f64().map(|v| v as usize)),
            Some(Value::String(s)) => s.parse().ok(),
            _ => None,
        }
    }
    for key in keys {
        if let Some(v) = get(config, key) {
            return Some(v);
        }
    }
    if let Some(text) = config.get("text_config") {
        for key in keys {
            if let Some(v) = get(text, key) {
                return Some(v);
            }
        }
    }
    None
}

fn cfg_bool(config: &Value, keys: &[&str]) -> Option<bool> {
    for key in keys {
        if let Some(v) = config.get(*key).and_then(Value::as_bool) {
            return Some(v);
        }
    }
    if let Some(text) = config.get("text_config") {
        for key in keys {
            if let Some(v) = text.get(*key).and_then(Value::as_bool) {
                return Some(v);
            }
        }
    }
    None
}

fn is_layer_word(word: &str) -> bool {
    matches!(word, "layers" | "layer" | "h" | "blocks" | "block")
}

/// Extract the layer number from a group such as `model.layers.3`.
fn layer_index(group: &str) -> Option<usize> {
    let parts: Vec<&str> = group.split('.').collect();
    for i in 0..parts.len().saturating_sub(1) {
        if is_layer_word(parts[i]) {
            if let Ok(n) = parts[i + 1].parse::<usize>() {
                return Some(n);
            }
        }
    }
    None
}

fn is_norm_name(name: &str) -> bool {
    name.contains("norm") || name.contains("ln_1") || name.contains("ln_2") || name.contains("ln_f")
}

fn is_ssm_name(name: &str) -> bool {
    if name.contains("mamba") || name.contains("ssm") {
        return true;
    }
    name.contains("mixer")
        && (name.contains("a_log")
            || name.contains("conv1d")
            || name.contains("dt_bias")
            || name.contains("in_proj")
            || name.contains("out_proj")
            || name.contains("x_proj")
            || name.contains("norm")
            || name.ends_with(".d"))
}

fn is_moe_name(name: &str) -> bool {
    name.contains("block_sparse_moe") || name.contains("moe") || name.contains("experts.")
}

fn is_attention_name(name: &str) -> bool {
    name.contains("self_attn")
        || name.contains("attn")
        || name.contains("attention")
        || name.contains("q_proj")
        || name.contains("k_proj")
        || name.contains("v_proj")
        || name.contains("o_proj")
        || name.contains("qkv")
}

fn is_mlp_name(name: &str) -> bool {
    name.contains("mlp")
        || name.contains("feed_forward")
        || name.contains("ffn")
        || name.contains("c_fc")
        || name.contains("fc1")
        || name.contains("fc2")
        || name.contains("intermediate.dense")
        || name.contains("output.dense")
        || name.contains(".w1")
        || name.contains(".w2")
        || name.contains(".w3")
}

enum NormBucket {
    Pre,
    Post,
    PostMlp,
}

fn norm_bucket(name: &str) -> NormBucket {
    if name.contains("input_layernorm")
        || name.contains("attention_norm")
        || name.contains("ln_1")
        || name.contains("norm1")
        || name.contains("pre_norm")
        || name.contains("pre_attention")
    {
        NormBucket::Pre
    } else if name.contains("attention.output")
        || name.contains("post_attention")
        || name.contains("pre_ff")
        || name.contains("ffn_norm")
        || name.contains("ln_2")
        || name.contains("norm2")
    {
        NormBucket::Post
    } else if name.contains("output.layernorm")
        || name.contains("post_ff")
        || name.contains("post_mlp")
        || name.contains("ln_3")
        || name.contains("norm3")
    {
        NormBucket::PostMlp
    } else {
        NormBucket::Post
    }
}

fn norm_parent(name: &str) -> &str {
    for suffix in [".weight", ".bias", ".gamma", ".beta"] {
        if let Some(parent) = name.strip_suffix(suffix) {
            return parent;
        }
    }
    name
}

fn attention_role(name: &str) -> Role {
    if name.contains("qkv") || name.contains("c_attn") {
        Role::QkvProj
    } else if name.contains("q_proj") || name.contains("query") {
        Role::QProj
    } else if name.contains("k_proj") || name.contains("key") {
        Role::KProj
    } else if name.contains("v_proj") || name.contains("value") {
        Role::VProj
    } else if name.contains("o_proj")
        || name.contains("out_proj")
        || name.contains("attention.output.dense")
        || name.contains("attn.c_proj")
        || name.ends_with(".dense.weight")
    {
        Role::OProj
    } else {
        Role::Other
    }
}

fn ssm_role(name: &str) -> Role {
    if name.contains("in_proj") {
        Role::SsmIn
    } else if name.contains("conv1d") {
        Role::SsmConv
    } else if name.contains("out_proj") {
        Role::SsmOut
    } else {
        Role::SsmParam
    }
}

fn mlp_role(name: &str) -> Role {
    if name.contains("gate_proj") || name.contains(".w1.") {
        Role::MlpGate
    } else if name.contains("up_proj")
        || name.contains(".w3.")
        || name.contains("c_fc")
        || name.contains("intermediate.dense")
        || name.contains("fc1")
    {
        Role::MlpUp
    } else if name.contains("down_proj")
        || name.contains(".w2.")
        || name.contains("fc2")
        || name.contains("c_proj")
        || name.contains("output.dense")
    {
        Role::MlpDown
    } else {
        Role::Other
    }
}

fn moe_role(name: &str) -> Role {
    if name.contains("experts.") {
        Role::Expert
    } else if name.contains("gate") {
        Role::Router
    } else {
        Role::Other
    }
}

fn semantic_dims(role: Role, shape: &[usize]) -> (Option<usize>, Option<usize>) {
    match role {
        Role::Embed => (shape.first().copied(), shape.get(1).copied()),
        Role::Head => (shape.get(1).copied(), shape.first().copied()),
        _ => match shape.len() {
            0 => (None, None),
            1 => (Some(shape[0]), Some(shape[0])),
            _ => (Some(shape[1]), Some(shape[0])),
        },
    }
}

fn tensor_info(group: &str, meta: &TensorMeta, role: Role) -> TensorInfo {
    let (in_dim, out_dim) = semantic_dims(role, &meta.shape);
    TensorInfo {
        name: meta.name.clone(),
        label: relative_label(group, &meta.name),
        shape: meta.shape.clone(),
        dtype: meta.dtype.as_str().to_string(),
        numel: meta.numel(),
        in_dim,
        out_dim,
        role,
    }
}

fn stage_params(stage: &Stage) -> usize {
    stage.tensors.iter().map(|t| t.numel).sum()
}

fn norm_stage(
    kind: StageKind,
    group: &str,
    parent: &str,
    metas: &[&TensorMeta],
    dims: &Dims,
) -> Stage {
    let mut stage = Stage::new(kind, group, relative_label(group, parent));
    stage.tensors = metas
        .iter()
        .map(|m| tensor_info(group, m, Role::Norm))
        .collect();
    let hidden = dims.hidden.or_else(|| metas.first().map(|m| m.shape[0]));
    stage.in_dim = hidden;
    stage.out_dim = hidden;
    stage.params = stage_params(&stage);
    stage
}

fn attention_stage(group: &str, metas: &[&TensorMeta], dims: &Dims) -> Stage {
    let label = if metas
        .iter()
        .any(|m| m.name.to_ascii_lowercase().contains("self_attn"))
    {
        "self_attn"
    } else if metas
        .iter()
        .any(|m| m.name.to_ascii_lowercase().contains("attn"))
    {
        "attn"
    } else {
        "attention"
    };
    let mut stage = Stage::new(StageKind::Attention, group, label.to_string());
    stage.tensors = metas
        .iter()
        .map(|m| tensor_info(group, m, attention_role(&m.name.to_ascii_lowercase())))
        .collect();
    let q = stage
        .tensors
        .iter()
        .find(|t| matches!(t.role, Role::QProj | Role::QkvProj));
    let o = stage.tensors.iter().find(|t| t.role == Role::OProj);
    stage.in_dim = q.and_then(|t| t.in_dim).or(dims.hidden);
    stage.out_dim = o.and_then(|t| t.out_dim).or(dims.hidden);
    stage.mid_dim = q.and_then(|t| t.out_dim);
    stage.params = stage_params(&stage);
    stage
}

fn ssm_stage(group: &str, metas: &[&TensorMeta], dims: &Dims) -> Stage {
    let label = if metas
        .iter()
        .any(|m| m.name.to_ascii_lowercase().contains("mamba"))
    {
        "mamba"
    } else {
        "ssm"
    };
    let mut stage = Stage::new(StageKind::Ssm, group, label.to_string());
    stage.tensors = metas
        .iter()
        .map(|m| tensor_info(group, m, ssm_role(&m.name.to_ascii_lowercase())))
        .collect();
    let input = stage.tensors.iter().find(|t| t.role == Role::SsmIn);
    let output = stage.tensors.iter().find(|t| t.role == Role::SsmOut);
    stage.in_dim = input.and_then(|t| t.in_dim).or(dims.hidden);
    stage.mid_dim = input.and_then(|t| t.out_dim);
    stage.out_dim = output.and_then(|t| t.out_dim).or(dims.hidden);
    if let Some(d_state) = dims.d_state {
        stage.note = Some(format!("d_state {d_state}"));
    }
    stage.params = stage_params(&stage);
    stage
}

fn mlp_stage(group: &str, metas: &[&TensorMeta], dims: &Dims) -> Stage {
    let label = if metas
        .iter()
        .any(|m| m.name.to_ascii_lowercase().contains("feed_forward"))
    {
        "feed_forward"
    } else {
        "mlp"
    };
    let mut stage = Stage::new(StageKind::Mlp, group, label.to_string());
    stage.tensors = metas
        .iter()
        .map(|m| tensor_info(group, m, mlp_role(&m.name.to_ascii_lowercase())))
        .collect();
    let up = stage
        .tensors
        .iter()
        .find(|t| matches!(t.role, Role::MlpUp | Role::MlpGate));
    let down = stage.tensors.iter().find(|t| t.role == Role::MlpDown);
    stage.in_dim = up.and_then(|t| t.in_dim).or(dims.hidden);
    stage.mid_dim = up.and_then(|t| t.out_dim).or(dims.ffn);
    stage.out_dim = down.and_then(|t| t.out_dim).or(dims.hidden);
    if stage.tensors.iter().any(|t| t.role == Role::MlpGate) {
        stage.note = Some("gate×up".to_string());
    }
    stage.params = stage_params(&stage);
    stage
}

fn expert_number(name: &str) -> Option<usize> {
    let marker = ".experts.";
    let start = name.find(marker)? + marker.len();
    let digits: String = name[start..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

fn moe_stage(group: &str, metas: &[&TensorMeta], dims: &Dims) -> Stage {
    let mut stage = Stage::new(StageKind::Moe, group, "moe".to_string());
    stage.tensors = metas
        .iter()
        .map(|m| tensor_info(group, m, moe_role(&m.name.to_ascii_lowercase())))
        .collect();
    let router = stage.tensors.iter().find(|t| t.role == Role::Router);
    let up = stage
        .tensors
        .iter()
        .find(|t| matches!(t.role, Role::MlpUp | Role::MlpGate));
    let down = stage.tensors.iter().find(|t| t.role == Role::MlpDown);
    stage.in_dim = router.and_then(|t| t.in_dim).or(dims.hidden);
    stage.mid_dim = up.and_then(|t| t.out_dim).or(dims.ffn);
    stage.out_dim = down.and_then(|t| t.out_dim).or(dims.hidden);
    let experts = stage
        .tensors
        .iter()
        .filter_map(|t| expert_number(&t.name.to_ascii_lowercase()))
        .max()
        .map(|n| n + 1)
        .or_else(|| router.and_then(|t| t.shape.first().copied()));
    if let Some(count) = experts {
        stage.note = Some(format!("{count} experts"));
    }
    stage.params = stage_params(&stage);
    stage
}

fn push_norm<'a>(
    groups: &mut Vec<(String, Vec<&'a TensorMeta>)>,
    parent: String,
    meta: &'a TensorMeta,
) {
    if let Some((_, members)) = groups.iter_mut().find(|(p, _)| p == &parent) {
        members.push(meta);
    } else {
        groups.push((parent, vec![meta]));
    }
}

fn build_block(layer: usize, group: &str, metas: &[&TensorMeta], dims: &Dims) -> Block {
    let mut pre_norms: Vec<(String, Vec<&TensorMeta>)> = Vec::new();
    let mut post_norms: Vec<(String, Vec<&TensorMeta>)> = Vec::new();
    let mut post_mlp_norms: Vec<(String, Vec<&TensorMeta>)> = Vec::new();
    let mut attn = Vec::new();
    let mut ssm = Vec::new();
    let mut mlp = Vec::new();
    let mut moe = Vec::new();
    let mut other = Vec::new();

    for meta in metas {
        let name = meta.name.to_ascii_lowercase();
        if is_ssm_name(&name) {
            ssm.push(*meta);
            continue;
        }
        if is_moe_name(&name) {
            moe.push(*meta);
            continue;
        }
        if is_norm_name(&name) {
            let parent = norm_parent(&meta.name).to_string();
            match norm_bucket(&name) {
                NormBucket::Pre => push_norm(&mut pre_norms, parent, meta),
                NormBucket::Post => push_norm(&mut post_norms, parent, meta),
                NormBucket::PostMlp => push_norm(&mut post_mlp_norms, parent, meta),
            }
            continue;
        }
        if is_attention_name(&name) {
            attn.push(*meta);
            continue;
        }
        if is_mlp_name(&name) {
            mlp.push(*meta);
            continue;
        }
        other.push(*meta);
    }

    let has_attn = !attn.is_empty();
    let has_ssm = !ssm.is_empty();
    let has_mlp = !mlp.is_empty();
    let has_moe = !moe.is_empty();

    let mut stages = Vec::new();
    for (parent, members) in &pre_norms {
        stages.push(norm_stage(StageKind::PreNorm, group, parent, members, dims));
    }
    if has_attn {
        stages.push(attention_stage(group, &attn, dims));
    }
    if has_ssm {
        stages.push(ssm_stage(group, &ssm, dims));
    }
    for (parent, members) in &post_norms {
        stages.push(norm_stage(
            StageKind::PostNorm,
            group,
            parent,
            members,
            dims,
        ));
    }
    if has_mlp {
        stages.push(mlp_stage(group, &mlp, dims));
    }
    if has_moe {
        stages.push(moe_stage(group, &moe, dims));
    }
    for (parent, members) in &post_mlp_norms {
        stages.push(norm_stage(
            StageKind::PostNorm,
            group,
            parent,
            members,
            dims,
        ));
    }
    if !other.is_empty() {
        let mut stage = Stage::new(StageKind::Other, group, "other".to_string());
        stage.tensors = other
            .iter()
            .map(|m| tensor_info(group, m, Role::Other))
            .collect();
        stage.params = stage_params(&stage);
        stages.push(stage);
    }

    let parallel = has_attn && has_ssm;
    if parallel {
        for stage in &mut stages {
            if matches!(stage.kind, StageKind::Attention | StageKind::Ssm) {
                stage.parallel = true;
            }
        }
    }
    if has_attn || has_ssm {
        if let Some(i) = stages
            .iter()
            .rposition(|s| matches!(s.kind, StageKind::Attention | StageKind::Ssm))
        {
            stages[i].residual = true;
        }
    }
    if has_mlp || has_moe {
        if let Some(i) = stages
            .iter()
            .rposition(|s| matches!(s.kind, StageKind::Mlp | StageKind::Moe))
        {
            stages[i].residual = true;
        }
    }

    let kind = if parallel {
        BlockKind::Hybrid
    } else if has_moe {
        BlockKind::Moe
    } else if has_attn {
        BlockKind::Attention
    } else if has_ssm {
        BlockKind::Mamba
    } else if has_mlp {
        BlockKind::Mlp
    } else {
        BlockKind::Unknown
    };

    let mut warnings = Vec::new();
    if kind == BlockKind::Unknown {
        warnings.push("no recognized attention, ssm, or mlp tensors".to_string());
    }
    if let (Some(heads), Some(head_dim)) = (dims.heads, dims.head_dim) {
        if let Some(q) = attn
            .iter()
            .find(|m| m.name.to_ascii_lowercase().contains("q_proj"))
        {
            if let Some(out) = q.shape.first().copied() {
                let expected = heads * head_dim;
                if out != expected {
                    warnings.push(format!("q_proj out {out} != heads*head_dim {expected}"));
                }
            }
        }
    }

    Block {
        index: layer,
        group: group.to_string(),
        kind,
        stages,
        params: metas.iter().map(|m| m.numel()).sum(),
        tensors: metas.len(),
        warnings,
    }
}

fn build_non_block(group: &str, metas: &[&TensorMeta], dims: &Dims) -> Stage {
    let lower: Vec<String> = metas.iter().map(|m| m.name.to_ascii_lowercase()).collect();
    let is_embed = lower.iter().any(|n| {
        n.contains("embed_tokens")
            || n.contains("word_embeddings")
            || n.contains("tok_embeddings")
            || n.contains("wte")
            || n.contains("wpe")
            || n.contains("position_embeddings")
            || n.contains("token_type_embeddings")
    });
    let is_head = lower.iter().any(|n| {
        n.contains("lm_head")
            || n.contains("output_layer")
            || n.contains("classifier")
            || (n.contains("score") && n.ends_with(".weight"))
    });
    let is_final_norm = lower.iter().any(|n| {
        n.contains("final_layernorm")
            || n.contains("ln_f")
            || n.contains("model.norm")
            || n.contains("transformer.ln_f")
    });

    let (kind, role) = if is_embed {
        (StageKind::Embed, Role::Embed)
    } else if is_head {
        (StageKind::Head, Role::Head)
    } else if is_final_norm {
        (StageKind::FinalNorm, Role::Norm)
    } else {
        (StageKind::Other, Role::Other)
    };

    let label = match kind {
        StageKind::Embed => "embed".to_string(),
        StageKind::Head => {
            if lower.iter().any(|n| n.contains("lm_head")) {
                "lm_head".to_string()
            } else {
                "head".to_string()
            }
        }
        StageKind::FinalNorm => group.rsplit('.').next().unwrap_or("final_norm").to_string(),
        _ => group.rsplit('.').next().unwrap_or(group).to_string(),
    };

    let mut stage = Stage::new(kind, group, label);
    stage.tensors = metas
        .iter()
        .map(|m| {
            let name = m.name.to_ascii_lowercase();
            let tensor_role = if is_norm_name(&name) {
                Role::Norm
            } else {
                role
            };
            tensor_info(group, m, tensor_role)
        })
        .collect();
    stage.params = stage_params(&stage);

    match kind {
        StageKind::Embed => {
            let first = stage
                .tensors
                .iter()
                .find(|t| t.role == Role::Embed)
                .or_else(|| stage.tensors.first());
            if let Some(t) = first {
                stage.in_dim = t.in_dim;
                stage.out_dim = t.out_dim;
            }
            if stage.tensors.len() > 1 {
                stage.note = Some(format!("{} tensors", stage.tensors.len()));
            }
        }
        StageKind::Head => {
            if let Some(t) = stage.tensors.first() {
                stage.in_dim = t.in_dim;
                stage.out_dim = t.out_dim;
            }
        }
        StageKind::FinalNorm => {
            let hidden = stage.tensors.first().and_then(|t| t.in_dim).or(dims.hidden);
            stage.in_dim = hidden;
            stage.out_dim = hidden;
        }
        _ => {
            if let Some(t) = stage.tensors.first() {
                stage.in_dim = t.in_dim;
                stage.out_dim = t.out_dim;
            }
        }
    }
    stage
}

fn merge_stage(slot: &mut Option<Stage>, stage: Stage) {
    match slot {
        Some(existing) => {
            existing.tensors.extend(stage.tensors);
            existing.params += stage.params;
            if existing.note.is_none() {
                existing.note = stage.note;
            }
        }
        None => *slot = Some(stage),
    }
}

/// Compact parameter count (`1.2B`, `7.9M`, `4.1K`).
pub fn fmt_params(n: usize) -> String {
    let value = n as f64;
    if value >= 1e9 {
        format!("{:.2}B", value / 1e9)
    } else if value >= 1e6 {
        format!("{:.2}M", value / 1e6)
    } else if value >= 1e3 {
        format!("{:.1}K", value / 1e3)
    } else {
        format!("{n}")
    }
}

fn fmt_opt(value: Option<usize>) -> String {
    value
        .map(|v| v.to_string())
        .unwrap_or_else(|| "-".to_string())
}

fn pair_label(left: Option<usize>, right: Option<usize>) -> String {
    match (left, right) {
        (Some(a), Some(b)) => format!("{a}→{b}"),
        (Some(a), None) => format!("{a}→?"),
        (None, Some(b)) => format!("?→{b}"),
        (None, None) => "-".to_string(),
    }
}
