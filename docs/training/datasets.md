# 数据集填写教程

[English](../en/training/datasets.md) · [训练教程](README.md) · [参数手册](parameters.md)

<details>
<summary>本页导航</summary>

- [一个 TOML 放模型、数据和训练参数](#一个-toml-放模型数据和训练参数)
- [多组数据与 defaults](#多组数据与-defaults)
- [同名 txt 与统一 prompt](#同名-txt-与统一-prompt)
- [尺寸与长宽比分桶](#尺寸与长宽比分桶)
- [真实 LQ/HQ 配对修复](#真实-lqhq-配对修复)
- [编辑、参考图、掩码和图层](#编辑参考图掩码和图层)
- [视频数据](#视频数据)
- [哪些变化需要重建缓存](#哪些变化需要重建缓存)

</details>

## 一个 TOML 放模型、数据和训练参数

不必维护独立 dataset TOML。在同一个文件中填写：

```toml
[model]
family = "z-image"
variant = "base"
weights = "/models/z-image.safetensors"
vae = "/models/ae.safetensors"
text_encoder = "/models/qwen3"

[dataset.groups.main]
kind = "image"
source = "/data/images"
cache_directory = "/data/cache/main"
resolution = [1024, 1024]
batch_size = 1

[train]
parameter_mode = "adapter"
learning_rate = 1e-4
max_updates = 1000

[train.adapter]
algorithm = "lora"
rank = 32
alpha = 32.0
```

这份最小训练配置可通过 validate；执行 cache 还需确认模型文件、tokenizer 和图片存在。训练方法默认流匹配；训练精度默认按底模解析。

## 多组数据与 defaults

```toml
[dataset.defaults]
resolution = [1024, 1024]
batch_size = 1
enable_bucket = true
caption_extension = ".txt"

[dataset.groups.portraits]
kind = "image"
source = "/data/portraits"
cache_directory = "/data/cache/portraits"
repeats = 3

[dataset.groups.scenes]
kind = "image"
source = "/data/scenes"
cache_directory = "/data/cache/scenes"
resolution = [768, 512]
batch_size = 2
repeats = 1
```

defaults 只放共享采样设置：resolution、batch_size、repeats、enable_bucket、bucket_no_upscale、prompt、caption_extension。路径、kind 和条件放在每个组中。组内字段覆盖 defaults。

portraits 的每张图片在数据轮转中出现 3 次，scenes 出现 1 次；组有不同图片数时，组频率还取决于图片数和分桶批量。repeats 不表示固定抽样百分比，也不改变 max_updates。不同 batch_size 混合时，每次更新的实际样本数可能不同。

组名用 main、portraits 等 ASCII 标识符；不能含横杠、空格或以数字开头。每组必须有独立 cache_directory，即使两个字符串写法不同但解析到同一目录也不允许。

## 同名 txt 与统一 prompt

```text
/data/portraits/
├── a.png
├── a.txt
├── b.jpg
└── b.txt
```

| 需要的文本策略 | 如何填写 |
| --- | --- |
| 每张图不同文本 | 不填 prompt，读取同名 caption_extension 文件 |
| 所有图片相同文本 | 在 defaults 或某个 group 填 prompt="统一描述" |
| 所有图片空文本 | 明确填 prompt=""，已有 txt 也会被覆盖 |
| 大部分组统一，某一组不同 | defaults.prompt 设置公共文本，再用 group.prompt 覆盖 |

TOML 没有 null。不要写 prompt=null，也不要把 "null" 当作删除默认值。若混合“统一文本组”和“逐图文本组”，将 prompt 仅写在需要统一文本的组中。

图片目录读取直属图片，不递归扫描子目录。新增图片或修改文本后重新 cache；不需要为全局 prompt 生成重复 txt。

## 尺寸与长宽比分桶

resolution=[宽,高]，单位像素。开启 enable_bucket 时按目标面积与原图宽高比选桶，然后缩放裁剪；关闭时使用固定分辨率裁剪。bucket_no_upscale=true 避免为了桶尺寸放大小图。

多尺度训练可以在 defaults 或单组中填写尺寸列表：

```toml
[dataset.groups.main]
source = "./images"
cache_directory = "./cache/main"
resolution = [[1024, 1024], [768, 768], [512, 512]]
batch_size = 1
enable_bucket = true
prompt = "a portrait photo"
```

每张图在每个尺度各生成一份训练样本，不是在这些尺寸中随机选一个。每档分别分桶；关闭分桶则按每个指定宽高缩放裁剪。三档的缓存分别写入 `cache/main/1024x1024`、`768x768`、`512x512`，训练按独立数据组混合，组名为 `main__1024x1024` 等。每档继承本组 repeats、batch_size、prompt 和参考图；默认按样本/批次混合，不因像素数增加采样权重。各档不会拼进同一批次，max_updates 仍是整个训练的更新总数。

单个 `[1024,1024]` 继续直接使用 cache_directory；嵌套列表即使只有一档也使用尺寸子目录。列表必须非空、尺寸为正整数且不能重复；修改尺寸列表后重新 cache。修复训练及 mid-timestep 校准目前仍要求统一的单一分辨率，多尺度列表用于生成/编辑训练。

一般图像家族使用 16 对齐尺寸；Qwen Image 2.1、H3 使用 32 对齐。图像尺寸越大，激活和注意力开销越高。先减 batch_size，再比较重算或降低 resolution。

参考图按自身尺寸分桶，同尺寸目标／参考配对共享缩放和裁剪；逐像素对齐的 control 和遮罩使用目标桶。原始构图没有对齐的图像，不会因为文件名相同就自动配准。配对修复前应先检查 LQ/HQ 的位置和尺寸。

普通图片与视频可在每个数据组设置 `horizontal_flip_probability = 0.5`，默认 `0.0`（关闭）。同一样本的 target、control、参考图、遮罩及前景层同步水平翻转，视频全部帧及窗口保持同一方向；音频与文本描述不改写。翻转在缓存编码前按 seed 和目标文件内容确定，缓存建好后方向固定；修改概率或 seed 后重新执行 cache。修复训练仍在训练时同步翻转 LQ/HQ，默认概率 `0.5`。

## 真实 LQ/HQ 配对修复

```toml
[dataset.groups.main]
kind = "restoration"
source = "/data/target"
low_quality_source = "/data/control"
cache_directory = "/data/cache/restoration"
resolution = [1024, 1024]
batch_size = 1
prompt = ""
horizontal_flip_probability = 0.0
```

source 是 HQ/target，low_quality_source 是输入 LQ/control，不要反填。两目录按文件主体配对，例如 target/a.png 对 control/a.jpg。成对水平翻转同时作用于 LQ/HQ，方向敏感时设 0。

已有真实图片时不填写 degradation。只有需要主动构造低质量输入时才使用 `[dataset.groups.NAME.degradation] enabled=true`，并删除同组 low_quality_source。两种来源可以放在不同组中，见 [restoration-mixed](../examples/restoration-mixed.toml)。所有修复组必须使用相同 resolution，以匹配校准尺度。

### 加速启动校验

图像缓存和恢复数据默认使用 4 个线程并行执行完整校验，包括图片／缓存哈希、caption 匹配和缓存头检查。按输入顺序汇总结果，不改变样本顺序或续训标识。最多排队 2 倍线程数的任务，不加载张量正文，避免为整个数据集堆积任务；扫描后继续请求系统回收文件页缓存。

```toml
[train]
dataset_validation_workers = 4
skip_dataset_validation = false
```

NVMe／SSD 可比较 4 和 8 的启动时间；机械盘或带宽受限的存储可设置 1，避免随机读取竞争。线程数范围为 1～32。实际提速取决于存储带宽和哈希吞吐，不减少需要校验的字节数。

### 跳过启动时的完整数据校验

数据和缓存已验证且保持不变时，可将以下字段合并到现有 `[train]`：

```toml
[train]
skip_dataset_validation = true
```

默认 `false`。此参数适用于图像缓存训练和图像恢复训练：跳过缓存文件的完整哈希与记录预检；恢复训练还跳过 HQ 图片、caption 的读取和内容匹配，改用缓存头中的来源标识。仍读取清单与必要的缓存头，检查模型类型、样本数、配对和分桶形状；按需加载数据时仍执行格式检查。真实 LQ 配对仍计算 LQ 哈希，以保留原有续训标识。合成退化无需这一轮图片内容扫描。此选项不影响视频／语言模型流程、缓存生成或模型权重哈希。

开关本身不改变续训标识，未改动的数据可直接续训。开启后不会发现被修改的 HQ、caption 或缓存内容；更换数据或重建缓存后应关闭此项完成校验。

### 合成超分退化

默认采用 Trainer 的两阶段退化结构，保留信号相关的相机 ISO 噪声，其中灰彩色噪声能量按 OMGSR 原版高斯范围标定；选中 ISO 后，10% 概率使用 1.5 倍噪声幅度。共享裁剪／水平翻转后，原始 HQ 始终作为监督目标：

1. 第一阶段包含 blur/sinc、resize、Gaussian／Poisson／ISO 噪声和混合压缩，80% 概率打乱整个阶段。
2. 第二阶段的可选 blur/sinc、resize 和噪声以 90% 概率打乱顺序，随后执行混合压缩，避免未压缩的 ISO 噪声直接进入输出。
3. resize 到原生 LQ 网格，再应用可选 sinc。仅保留两阶段内的压缩，全流程共压缩两次。
4. 回到 HQ 尺寸，再 clip 和 8-bit 量化。

每次 resize 等概率选择 area、bilinear、bicubic 或 nearest，统一按实际整数尺寸定义像素坐标。bilinear/bicubic 使用 `align_corners=false`；area 按实际像素覆盖面积加权；nearest 按像素中心选点，正好等距时取两侧平均，避免方向性偏移。第二阶段直接计算 `int(H / scale * factor)` 和 `int(W / scale * factor)`，避免重复取整。


固定使用 OMGSR 8× 时，在各合成组的 `degradation` 表中设置 `enabled = true` 和 `recipe = "omgsr_sr_8x"`。仅设置 `scale = 8.0` 会使用普通退化。

在合成组的 `degradation` 表中设置 `upstream_rotation = true` 后，默认使用合并的 AdaBridge-SR / DNF-SR / OMGSR 配方。在 512×512 使用 4×，其他尺寸使用 8×。所有缩放按实际整数输出网格的像素中心对齐，面积插值使用精确像素覆盖。该配方替代组原有的 `scale`、分阶段与颜色参数。切换会改变训练分布与续训身份。

可为合成数据组增加 `[dataset.groups.<组名>.degradation.extreme]`，启用参考 BSRGAN 的高倍率配方。`probability = 0.15` 指该组 15% 的样本使用此配方，其余沿用组原有退化。`scale = 16`、`intermediate_scale = 4` 时，1024×1024 先经过 256×256，再交付 64×64，最后居中双三次回到 1024×1024。`shuffle_probability` 控制模糊、RGB 相关高斯噪声、实际 JPEG 和第一次缩放的顺序扰动。最终降采样在这些操作全部完成后执行。`blur_sigma`、`gaussian_sigma`、`rgb_correlation`、`jpeg_quality` 和 `resize_mode` 可独立配置。该配方及其参数会进入续训数据身份。 配置 `secondary_scale` 后，剩余样本也采用同一 BSRGAN 风格流程。例如 `scale = 12`、`secondary_scale = 8`、`probability = 0.5` 等概率抽取两档。

```toml
[dataset.groups.synthetic.degradation]
enabled = true
scale = 4.0
```

两阶段 resize 范围为 [0.5,1.3] / [0.8,1.1]，上采样／下采样／保持概率为 [0.15,0.75,0.10] / [0.25,0.45,0.30]；下采样因子不低于 1/scale。`scale` 默认 4x，支持 1～16 的固定倍率或 `[4.0,8.0]` 连续按样本确定性采样。

两阶段 Gaussian／Poisson／ISO 概率为 [0.30,0.20,0.50] / [0.25,0.15,0.60]，灰噪声概率均为 25%。Gaussian sigma 为 [1,10]/[1,8]，Poisson scale 为 [0.05,1.2]/[0.05,1]。ISO shot 为 [0.0008,0.015]/[0.001,0.02]，read 为 [0.0001,0.006]/[0.0002,0.008]，红蓝增益为 [0.92,1.15]/[0.9,1.2]。`gaussian_probability` 和 `iso_probability` 为绝对概率，剩余概率为 Poisson。

第一／二阶段 JPEG、WebP、JPEG2000 概率为 [0.65,0.25,0.10]/[0.60,0.30,0.10]。质量区间分别为 JPEG [45,98]/[40,100]、WebP [50,95]/[45,95]、JPEG2000 [65,90]/[60,95]。JPEG2000 数值直接传给 OpenCV 的 COMPRESSION_X1000，并非 JPEG 质量分数；不足 32 像素的轴先反射补边，编码后裁回原尺寸。三个编码器均保持 RGB 通道语义。

512×512 裁剪使用 7～21 奇数核，其余尺寸使用 11～41 奇数核，并补零到最大支撑。六类 blur 概率为 [0.50,0.25,0.10,0.05,0.07,0.03]，sigma 为 [0.2,2.2]/[0.2,1.0]。第二阶段 blur 概率 35%，每阶段条件 sinc 替换 15%，final sinc 70%。

训练和标定共享 `degrade_pair`，返回对齐 LQ 和未修改的 HQ。更换配方后需重新标定；不同退化策略的检查点不能作为完全一致的断点续训。


## 编辑、参考图、掩码和图层

| 字段 | 填什么 | 模型范围 |
| --- | --- | --- |
| reference_sources | 有序参考图目录列表 | FLUX Kontext/Fill、FLUX.2/3、支持编辑/参考的 Qwen |
| mask_source | 与目标主体匹配的掩码目录 | FLUX Fill |
| layer_sources | 独立 RGBA 前景图层目录列表 | Qwen layered |
| control_source | 对齐控制目录 | Wan |

这些目录是目标的条件，不是独立训练组。列表顺序决定参考/图层顺序。按[模型指南](models.md#编辑参考图与图层)选择对应变体；不支持的组合在读权重前报错。

## 视频数据

```toml
[dataset.groups.main]
kind = "video"
source = "/data/videos"
cache_directory = "/data/cache/wan"
resolution = [512, 512]
batch_size = 1

[dataset.groups.main.video]
target_frames = [81]
extraction = "head"
max_frames = 129
target_fps = 16.0
fps_resampling = "fractional"
```

这个窗口配置供 Wan 使用：帧数满足 1+4k。head 从开头提取；需要不同窗口策略时查看 target_frames、extraction、stride、samples 的[参数表](parameters.md)。

H3 复制其专用示例：24 FPS、timestamps 重采样、17n+5 帧、batch_size=1，并准备原生 AV JSONL 记录。不要将普通视频目录配置直接改 family 当作 H3 输入。

## 哪些变化需要重建缓存

| 变化 | 操作 |
| --- | --- |
| 图片、txt、prompt、参考图/掩码/图层 | 重新 cache |
| VAE、文本编码器、tokenizer、resolution 或桶规则 | 重新 cache |
| 仅学习率、训练长度、输出周期 | 不因这些字段本身要求重新编码；续训仍检查数值配置身份 |
| 修复训练 | 缓存后继续保留 LQ/HQ，训练会实时读取 |

每次 cache 完整重建，全部成功后替换旧缓存。不要用同时运行的训练读取正在重建的缓存。

---

[文档首页](../README.md) · [参数参考](parameters.md) · [故障排查](../troubleshooting.md)
