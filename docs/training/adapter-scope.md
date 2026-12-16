# LoRA 选层与 SimpleTuner 对照

`[train]` 下的 `adapter_scope = "native"` 保留原有选层。使用标准 LoRA 时，可改为 `adapter_scope = "simpletuner"`。下表根据 SimpleTuner `5fad66e8` 的 `DEFAULT_LORA_TARGET` 对照 UniTuner 的原生投影名。选层后再应用 `include_layers` 和 `exclude_layers`，匹配不到会报错。切换范围会改变断点身份，需要新建训练。LoHa、LoKr 和全参训练继续使用 `native`。

| 模型 | `simpletuner` 训练范围 | 训练时的注意事项 |
| --- | --- | --- |
| Ideogram 4.6 dev | 每层 `attention.qkv`、`attention.o` 和 `feed_forward.w1/w2/w3` | 与原生范围相同。全参模式也冻结 `llm_cond_norm` 和 `llm_cond_proj` |
| FLUX.1 | 双流图像注意力 QKV 和输出、单流 `linear1` 的 QKV 行 | 单流 MLP 对应的上投影行保持为零，保存时保留原始形状 |
| FLUX.2 | 双流图像注意力 QKV 和输出、单流 QKV 与 MLP 融合输入投影 | SimpleTuner 明确选择 `attn.to_qkv_mlp_proj`，因此单流包含 MLP 行 |
| FLUX3 | 图像、条件图像、文本和单流块的 Q、K、V、输出 | 排除 FFN |
| Z-Image | 主干和 refiner 中的注意力 Q、K、V、输出 | 原生默认只选主干注意力和 FFN |
| Qwen Image、Qwen Image 2.1 | `attn.to_q/to_k/to_v/to_out.0` | 排除附加文本投影和 MLP |
| MOSS Image | `proj.q/k/v/o`、文本 `qkv` 和前两个文本块的 `proj` | 不训练独立文本编码器 |
| Krea2 | 主干和文本融合块的 `attn.wq/wk/wv/wo` | 排除调制层和 FFN |
| Wan | 自注意力和交叉注意力的 Q、K、V、输出 | 双专家分别选层 |
| MiniMax-H3、H3-Image | 残差块 `attn.qkv_proj` 和 `attn.out_proj` | H3-Image 沿用 H3 骨干规则，仅支持 ComfyUI 适配器导出 |

## 训练与推理

选层只控制可训练投影。原生融合 QKV 共享一个 LoRA 输入因子。这与分别训练三个独立输入因子的参数量和优化轨迹不同。FLUX.1 和 FLUX.2 继续使用 Musubi 动态采样，其余架构继续使用各自的时间步、噪声和推理策略。

[Ideogram 训练示例](../examples/ideogram46-flow.toml) 使用随目标分辨率变化的 logit-normal 采样。以噪声占比 σ 混合样本，模型时间为 `1 - σ`，将模型输出取负后与 `noise - clean` 比较。参考图保持干净，不参与目标损失。[推理示例](../examples/ideogram46-generate.toml) 使用官方 12 步 CFG-free Euler 预设，省略负面提示词、guidance 和 shift。全参推理时将 `model.weights` 改为导出的模型并删除两个 adapter 表。

## 导出与回载

`output.adapter_format = "diffusers"` 导出标准 LoRA A/B，将 `alpha / rank` 乘进 B。回载时按文件元数据解释缩放，避免重复应用训练 alpha。外部适配器必须使用可识别的投影名和配置的 rank。可以只提供部分原生层，但同一融合投影的所有切片必须完整且共享 A。不支持 DoRA。未提供缩放元数据时按 alpha 等于 rank 处理。

`tests/adapters/test_diffusers_publication.py` 对比导出、回载前后的有效权重增量。`tests/application/test_ideogram46_flow.py` 使用缩小模型覆盖缓存、训练、断点恢复、预览和生成。测试不涉及第三方应用实际导入或生产规模 GPU 训练。
