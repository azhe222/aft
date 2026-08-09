"""Faithful 包：论文《An Attention Free Transformer》的可测试复现实现。

对外暴露三个 AFT 变体、AFT-conv 和自回归模型，供训练脚本、测试和
第三方代码直接 import。
"""

from .aft import AFTAutoregressiveModel, AFTFull, AFTLocal, AFTSimple
from .vision import AFTConv2d, AFTConvImageClassifier

# 明确列出公共 API，避免 from faithful import * 时泄漏内部符号。
__all__ = [
    "AFTAutoregressiveModel",
    "AFTFull",
    "AFTLocal",
    "AFTSimple",
    "AFTConv2d",
    "AFTConvImageClassifier",
]
