# 模型评估

本目录用于复现 README 中最终模型（`best_AnchorBaseDet_can2_5_n_20260731011647.kmodel`）的评估结果。

## 数据来源

- `data/test.json`、`data/val.json`：最终 v3 数据集的测试集/验证集真值（COCO 格式）
- `data/test_pred.json`：AICube 导出的测试集预测结果
- `data/val_pred.json`：AICube 导出的验证集预测结果（原始文件名 `nanodet_Mb3L10_val_pred.json`）
- 预测文件为单类别 `ball` 的原始检测结果，包含每张图的 300 个候选框

## 评估方式

- 采用 COCO 风格的 101 点插值 AP
- IoU 阈值从 0.5 到 0.95，步长 0.05
- `Precision/Recall` 在置信度阈值 0.4（与 `deploy_config.json` 一致）、IoU 阈值 0.5 下统计
- 仅使用 Python 标准库，无需额外安装依赖

## 运行

在仓库根目录执行：

```powershell
python evaluation/eval_coco.py
```

脚本会生成 `evaluation/metrics.json`，并输出：

```text
test: images=14 gt=14 mAP50=1.0000 mAP50-95=0.6639 P@0.4=1.0000 R@0.4=1.0000
val: images=14 gt=14 mAP50=1.0000 mAP50-95=0.6903 P@0.4=0.9333 R@0.4=1.0000
```

## 说明

test 和 val 各只有 14 张固定机位图像，数据量较小。该结果只代表当前采集场景下的表现，不能作为泛化性能的保证。
