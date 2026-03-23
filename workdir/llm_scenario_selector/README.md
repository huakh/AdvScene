# LLM Scenario Selector - 基于 Qwen 的对抗场景选择器

使用阿里云 Qwen (通义千问) 大语言模型，通过自然语言描述选择并运行 HUGSIM 对抗仿真场景。

## 功能特性

- **自然语言场景选择**: 用自然语言描述想要测试的驾驶场景
- **Qwen API 支持**: 支持 Qwen3、qwen-max、qwen-plus 等多种模型
- **双接入模式**: 支持 OpenAI 兼容模式和 DashScope SDK
- **自动仿真执行**: 选择场景后自动执行闭环仿真
- **视频生成**: 自动生成驾驶仿真视频

## 快速开始

### 1. 获取 API Key

访问 [DashScope 控制台](https://dashscope.console.aliyun.com/apiKey) 获取 API Key。

### 2. 设置环境变量

```bash
export DASHSCOPE_API_KEY="your-api-key"

# 可选: 指定模型 (默认 qwen-plus)
export QWEN_MODEL="qwen-plus"
```

### 3. 安装依赖

```bash
pip install openai  # 推荐，使用 OpenAI 兼容模式
# 或
pip install dashscope  # 使用 DashScope SDK
```

### 4. 命令行使用

```bash
# 基本用法 - 选择并运行场景
python -m workdir.llm_scenario_selector.main "模拟一个前方车辆突然急刹的场景"

# 仅选择场景，不执行仿真
python -m workdir.llm_scenario_selector.main "后方车辆高速追尾" --dry-run

# 交互模式
python -m workdir.llm_scenario_selector.main -i

# 列出所有可用场景
python -m workdir.llm_scenario_selector.main --list

# 列出可用的 Qwen 模型
python -m workdir.llm_scenario_selector.main --list-models

# 显示环境变量帮助
python -m workdir.llm_scenario_selector.main --help-env
```

### 5. Python 代码使用

```python
from workdir.llm_scenario_selector import LLMScenarioSelector

# 创建选择器 (自动从环境变量读取 API Key)
selector = LLMScenarioSelector()

# 运行完整流程
result = selector.run("模拟一个后方车辆高速追尾的场景")
print(f"选择场景: {result.scenario_name}")
print(f"视频路径: {result.video_path}")

# 仅选择场景
selection = selector.select_only("双车夹击场景")
print(f"推荐场景: {selection.scenario.name}")
print(f"置信度: {selection.confidence}")

# 直接运行指定场景
result = selector.run_scenario_directly(
    "workdir/configs/adversarial_scenarios/front_brake_single.yaml"
)
```

## 可用模型

| 模型名称 | 说明 | 推荐场景 |
|---------|------|---------|
| qwen-plus | 性价比高，推荐使用 | 日常使用 |
| qwen-max | 旗舰模型，效果最好 | 复杂场景 |
| qwen-turbo | 速度快 | 快速测试 |
| qwen3-235b-a22b | Qwen3 旗舰 | 高精度需求 |
| qwen3-32b | Qwen3 32B | 平衡选择 |
| qwq-32b | 推理模型 | 复杂推理 |

## 支持的场景类型

| 场景类型 | 描述 | 示例输入 |
|---------|------|---------|
| 前方急刹 | NPC在Ego前方突然刹车 | "前方车辆急刹"、"紧急制动测试" |
| 后方追尾 | NPC从后方高速逼近 | "后方追尾"、"被追尾场景" |
| 侧方别车 | NPC从侧方切入车道 | "左侧别车"、"强行变道" |
| 多车围堵 | 多NPC协同围堵 | "双车夹击"、"多车围堵" |
| 十字路口 | 路口冲突场景 | "十字路口冲突"、"闯红灯场景" |
| 高速汇入 | 高速公路合流冲突 | "匝道汇入"、"高速合流" |

## 配置选项

### 命令行参数

| 参数 | 说明 | 默认值 |
|-----|------|-------|
| `--model` | Qwen 模型名称 | qwen-plus |
| `--ad` | AD 系统 | ltf |
| `--ad-cuda` | CUDA 设备 | 0 |
| `--max-steps` | 最大仿真步数 | 400 |
| `--skip-video` | 跳过视频生成 | False |
| `--dry-run` | 仅选择不仿真 | False |
| `--output-json` | 输出 JSON 文件 | None |

### 环境变量

```bash
# Qwen API 配置 (必需)
DASHSCOPE_API_KEY     # DashScope API 密钥

# Qwen 模型配置 (可选)
QWEN_MODEL            # 模型名称 (默认: qwen-plus)
QWEN_BASE_URL         # 自定义 API 地址 (用于代理)
QWEN_REGION           # API 区域 (china/singapore)
QWEN_TEMPERATURE      # 生成温度 (默认: 0.3)

# 仿真配置
HUGSIM_AD_SYSTEM      # AD 系统 (uniad/vad/ltf)
HUGSIM_AD_CUDA        # CUDA 设备 ID
HUGSIM_MAX_STEPS      # 最大仿真步数
```

## API 接入方式

### 方式1: OpenAI 兼容模式 (推荐)

```python
from workdir.llm_scenario_selector import QwenClient

client = QwenClient(
    api_key="your-dashscope-api-key",
    model="qwen-plus"
)
response = client.chat("帮我选择一个对抗场景")
```

### 方式2: DashScope SDK 模式

```python
from workdir.llm_scenario_selector import QwenClient

client = QwenClient(
    api_key="your-api-key",
    model="qwen-plus",
    use_dashscope_sdk=True  # 使用 DashScope SDK
)
response = client.chat("帮我选择一个对抗场景")
```

## 项目结构

```
workdir/llm_scenario_selector/
├── __init__.py           # 模块入口
├── llm_client.py         # Qwen LLM 客户端
├── scenario_selector.py  # 场景选择器
├── simulation_runner.py  # 仿真运行器
├── main.py               # 主入口和命令行接口
├── config.py             # 配置管理
└── README.md             # 文档

workdir/configs/adversarial_scenarios/
├── front_brake_single.yaml       # 前方急刹
├── rear_chase_aggressive.yaml    # 后方追尾
├── side_cutin_left.yaml          # 左侧别车
├── side_cutin_right.yaml         # 右侧别车
├── multi_block_dual.yaml         # 双车围堵
├── multi_squeeze_triple.yaml     # 三车挤压
├── intersection_conflict.yaml    # 十字路口
└── highway_merge_conflict.yaml   # 高速汇入
```

## 添加自定义场景

在 `workdir/configs/adversarial_scenarios/` 目录下创建 YAML 文件:

```yaml
# my_custom_scenario.yaml
description: "自定义场景描述"
tags:
  - custom
  - test

scene_name: scene-0167
mode: adversarial_test
iteration: 30000

plan_list:
  - - 0.0          # a 坐标
    - 20.0         # b 坐标
    - 0.0          # height
    - 0.0          # yaw
    - 10.0         # 初始速度
    - "models/npc/sedan"
    - "AdversarialController"
    - collision_mode: allow_ego_contact
      initial_speed: 10.0

start_ab: [0.0, 0.0]
start_vel: 10.0
start_yaw: 0.0
```

## 注意事项

1. **API 费用**: 使用 Qwen API 会产生费用，qwen-plus 性价比最高
2. **仿真时间**: 完整仿真可能需要几分钟
3. **GPU 资源**: 仿真需要 GPU 资源
4. **网络连接**: 需要能访问阿里云 DashScope API

## 故障排除

### API 密钥错误
```
请设置 DASHSCOPE_API_KEY 环境变量
```
- 检查 API 密钥是否正确设置
- 访问 https://dashscope.console.aliyun.com/apiKey 获取密钥

### 模型调用失败
- 检查网络连接
- 尝试使用其他模型 (如 qwen-turbo)
- 检查 API 余额

### 仿真执行失败
- 检查 CUDA 设备是否可用
- 检查 AD 系统路径是否正确配置

## License

MIT License
