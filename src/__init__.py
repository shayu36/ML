"""自研红色字符识别框架（无预训练 / 无 torchvision 现成模型）。

模块:
  config   常量与路径
  blocks   自研卷积构件 (ConvBNAct / SEBlock / ResBlock)
  color    颜色前端 (可学习红度 + 红/非红边界)
  model    CharColorNet (颜色前置 -> 卷积主干 -> 红度门控 -> 注意力头)
  data     数据集 / 增广 (含随机干扰线)
  engine   训练 / 评估 / EMA / 损失 / 指标
"""
