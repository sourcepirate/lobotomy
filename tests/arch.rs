use std::path::Path;

use lobotomy::model::arch::{build_arch, BlockKind, StageKind};
use lobotomy::model::safetensors::{write_file, TensorSource};
use lobotomy::model::{build_index, ModelIndex};

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn tensor(name: &str, shape: Vec<usize>) -> (String, String, Vec<usize>, TensorSource) {
    let numel: usize = shape.iter().product();
    (
        name.to_string(),
        "F32".to_string(),
        shape,
        TensorSource::Bytes(f32_bytes(&vec![0.1; numel])),
    )
}

fn write_model(
    dir: &Path,
    config: &str,
    tensors: Vec<(String, String, Vec<usize>, TensorSource)>,
) -> ModelIndex {
    let root = dir.join("model");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("config.json"), config).unwrap();
    write_file(&root.join("model.safetensors"), &tensors).unwrap();
    build_index(root.to_str().unwrap(), None, false).unwrap()
}

fn llama_fixture(dir: &Path) -> ModelIndex {
    let config = r#"{
        "model_type": "llama",
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "intermediate_size": 16,
        "vocab_size": 32,
        "num_hidden_layers": 1,
        "tie_word_embeddings": false
    }"#;
    let mut tensors = vec![
        tensor("model.embed_tokens.weight", vec![32, 8]),
        tensor("lm_head.weight", vec![32, 8]),
        tensor("model.norm.weight", vec![8]),
    ];
    let layer = "model.layers.0";
    tensors.push(tensor(&format!("{layer}.input_layernorm.weight"), vec![8]));
    tensors.push(tensor(
        &format!("{layer}.self_attn.q_proj.weight"),
        vec![8, 8],
    ));
    tensors.push(tensor(
        &format!("{layer}.self_attn.k_proj.weight"),
        vec![8, 8],
    ));
    tensors.push(tensor(
        &format!("{layer}.self_attn.v_proj.weight"),
        vec![8, 8],
    ));
    tensors.push(tensor(
        &format!("{layer}.self_attn.o_proj.weight"),
        vec![8, 8],
    ));
    tensors.push(tensor(
        &format!("{layer}.post_attention_layernorm.weight"),
        vec![8],
    ));
    tensors.push(tensor(
        &format!("{layer}.mlp.gate_proj.weight"),
        vec![16, 8],
    ));
    tensors.push(tensor(&format!("{layer}.mlp.up_proj.weight"), vec![16, 8]));
    tensors.push(tensor(
        &format!("{layer}.mlp.down_proj.weight"),
        vec![8, 16],
    ));
    write_model(dir, config, tensors)
}

fn hybrid_fixture(dir: &Path) -> ModelIndex {
    let config = r#"{
        "model_type": "falcon_h1",
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "intermediate_size": 16,
        "vocab_size": 32,
        "num_hidden_layers": 1,
        "tie_word_embeddings": true,
        "mamba_d_state": 4
    }"#;
    let layer = "model.layers.0";
    let tensors = vec![
        tensor("model.embed_tokens.weight", vec![32, 8]),
        tensor(&format!("{layer}.input_layernorm.weight"), vec![8]),
        tensor(&format!("{layer}.self_attn.q_proj.weight"), vec![8, 8]),
        tensor(&format!("{layer}.self_attn.k_proj.weight"), vec![4, 8]),
        tensor(&format!("{layer}.self_attn.v_proj.weight"), vec![4, 8]),
        tensor(&format!("{layer}.self_attn.o_proj.weight"), vec![8, 8]),
        tensor(&format!("{layer}.mamba.in_proj.weight"), vec![16, 8]),
        tensor(&format!("{layer}.mamba.conv1d.weight"), vec![16, 1, 4]),
        tensor(&format!("{layer}.mamba.conv1d.bias"), vec![16]),
        tensor(&format!("{layer}.mamba.out_proj.weight"), vec![8, 16]),
        tensor(&format!("{layer}.mamba.A_log"), vec![2]),
        tensor(&format!("{layer}.mamba.D"), vec![2]),
        tensor(&format!("{layer}.mamba.dt_bias"), vec![2]),
        tensor(&format!("{layer}.pre_ff_layernorm.weight"), vec![8]),
        tensor(
            &format!("{layer}.feed_forward.gate_proj.weight"),
            vec![16, 8],
        ),
        tensor(&format!("{layer}.feed_forward.up_proj.weight"), vec![16, 8]),
        tensor(
            &format!("{layer}.feed_forward.down_proj.weight"),
            vec![8, 16],
        ),
        tensor("model.final_layernorm.weight", vec![8]),
    ];
    write_model(dir, config, tensors)
}

fn moe_fixture(dir: &Path) -> ModelIndex {
    let config = r#"{
        "model_type": "mixtral",
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "intermediate_size": 16,
        "vocab_size": 32,
        "num_hidden_layers": 1,
        "num_local_experts": 2
    }"#;
    let layer = "model.layers.0";
    let mut tensors = vec![
        tensor("model.embed_tokens.weight", vec![32, 8]),
        tensor("lm_head.weight", vec![32, 8]),
        tensor("model.norm.weight", vec![8]),
        tensor(&format!("{layer}.input_layernorm.weight"), vec![8]),
        tensor(&format!("{layer}.self_attn.q_proj.weight"), vec![8, 8]),
        tensor(&format!("{layer}.self_attn.k_proj.weight"), vec![8, 8]),
        tensor(&format!("{layer}.self_attn.v_proj.weight"), vec![8, 8]),
        tensor(&format!("{layer}.self_attn.o_proj.weight"), vec![8, 8]),
        tensor(&format!("{layer}.post_attention_layernorm.weight"), vec![8]),
        tensor(&format!("{layer}.block_sparse_moe.gate.weight"), vec![2, 8]),
    ];
    for expert in 0..2 {
        tensors.push(tensor(
            &format!("{layer}.block_sparse_moe.experts.{expert}.w1.weight"),
            vec![16, 8],
        ));
        tensors.push(tensor(
            &format!("{layer}.block_sparse_moe.experts.{expert}.w2.weight"),
            vec![8, 16],
        ));
        tensors.push(tensor(
            &format!("{layer}.block_sparse_moe.experts.{expert}.w3.weight"),
            vec![16, 8],
        ));
    }
    write_model(dir, config, tensors)
}

#[test]
fn infers_llama_blocks_and_dimensions() {
    let tmp = tempfile::tempdir().unwrap();
    let index = llama_fixture(tmp.path());
    let arch = build_arch(&index);

    assert_eq!(arch.family, "llama");
    assert_eq!(arch.dims.hidden, Some(8));
    assert_eq!(arch.dims.heads, Some(2));
    assert_eq!(arch.dims.kv_heads, Some(2));
    assert_eq!(arch.dims.head_dim, Some(4));
    assert_eq!(arch.dims.ffn, Some(16));
    assert_eq!(arch.dims.vocab, Some(32));
    assert_eq!(arch.blocks.len(), 1);
    assert!(arch.embed.is_some());
    assert!(arch.final_norm.is_some());
    assert!(arch.head.is_some());
    assert!(!arch.head_tied);

    let block = &arch.blocks[0];
    assert_eq!(block.kind, BlockKind::Attention);
    assert_eq!(
        block.stages.iter().map(|s| s.kind).collect::<Vec<_>>(),
        vec![
            StageKind::PreNorm,
            StageKind::Attention,
            StageKind::PostNorm,
            StageKind::Mlp
        ]
    );
    let attention = block
        .stages
        .iter()
        .find(|s| s.kind == StageKind::Attention)
        .unwrap();
    assert!(attention.residual);
    assert_eq!(attention.in_dim, Some(8));
    assert_eq!(attention.out_dim, Some(8));
    let mlp = block
        .stages
        .iter()
        .find(|s| s.kind == StageKind::Mlp)
        .unwrap();
    assert!(mlp.residual);
    assert_eq!(mlp.mid_dim, Some(16));
    assert!(mlp.note.as_deref().unwrap_or("").contains("gate"));

    let pipeline = arch.pipeline();
    let labels: Vec<&str> = pipeline.iter().map(|n| n.label.as_str()).collect();
    assert_eq!(labels, ["embed", "B0 attention", "final norm", "lm_head"]);
    assert_eq!(
        arch.total_params,
        index.tensors.iter().map(|t| t.numel()).sum::<usize>()
    );
}

#[test]
fn infers_hybrid_attention_mamba_and_tied_head() {
    let tmp = tempfile::tempdir().unwrap();
    let index = hybrid_fixture(tmp.path());
    let arch = build_arch(&index);

    assert_eq!(arch.family, "falcon_h1");
    assert_eq!(arch.dims.hidden, Some(8));
    assert_eq!(arch.dims.d_state, Some(4));
    let block = &arch.blocks[0];
    assert_eq!(block.kind, BlockKind::Hybrid);
    assert!(block.has_attention());
    assert!(block.has_ssm());

    let attention = block
        .stages
        .iter()
        .find(|s| s.kind == StageKind::Attention)
        .unwrap();
    let ssm = block
        .stages
        .iter()
        .find(|s| s.kind == StageKind::Ssm)
        .unwrap();
    assert!(attention.parallel);
    assert!(ssm.parallel);
    assert!(!attention.residual);
    assert!(ssm.residual);
    assert_eq!(ssm.in_dim, Some(8));
    assert_eq!(ssm.mid_dim, Some(16));
    assert_eq!(ssm.out_dim, Some(8));

    let mlp = block
        .stages
        .iter()
        .find(|s| s.kind == StageKind::Mlp)
        .unwrap();
    assert!(mlp.residual);

    assert!(arch.head_tied);
    let head = arch.head.as_ref().unwrap();
    assert!(head.tensors.is_empty());
    assert_eq!(head.in_dim, Some(8));
    assert_eq!(head.out_dim, Some(32));
    let pipeline = arch.pipeline();
    assert_eq!(pipeline.last().unwrap().subtitle, "tied");
}

#[test]
fn infers_moe_experts() {
    let tmp = tempfile::tempdir().unwrap();
    let index = moe_fixture(tmp.path());
    let arch = build_arch(&index);

    let block = &arch.blocks[0];
    assert_eq!(block.kind, BlockKind::Moe);
    assert!(block.has_attention());
    assert!(block.has_moe());
    let moe = block
        .stages
        .iter()
        .find(|s| s.kind == StageKind::Moe)
        .unwrap();
    assert!(moe.note.as_deref().unwrap_or("").contains("2 experts"));
    assert_eq!(moe.mid_dim, Some(16));
    assert_eq!(arch.dims.ffn, Some(16));
}

#[test]
fn mixer_only_blocks_are_treated_as_mamba() {
    let tmp = tempfile::tempdir().unwrap();
    let index = write_model(
        tmp.path(),
        r#"{"model_type": "mamba"}"#,
        vec![
            tensor("model.layers.0.mixer.in_proj.weight", vec![8, 4]),
            tensor("model.layers.0.mixer.A_log", vec![4]),
            tensor("model.layers.0.mixer.D", vec![4]),
        ],
    );
    let arch = build_arch(&index);
    assert_eq!(arch.blocks.len(), 1);
    assert_eq!(arch.blocks[0].kind, BlockKind::Mamba);
    assert_eq!(arch.dims.hidden, Some(4));
    assert_eq!(arch.total_params, 40);
}

#[test]
fn unknown_models_do_not_panic() {
    let tmp = tempfile::tempdir().unwrap();
    let index = write_model(
        tmp.path(),
        "{}",
        vec![
            tensor("mystery.weight", vec![4, 2]),
            tensor("other.thing", vec![3]),
        ],
    );
    let arch = build_arch(&index);
    assert!(arch.blocks.is_empty());
    assert_eq!(arch.unknown_tensors.len(), 2);
    assert_eq!(arch.unknown_params, 11);
}
