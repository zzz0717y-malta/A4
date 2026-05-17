# CIFAR 图像分类与优化可视化示例

这个目录是一份从零实现的课程示例，覆盖：

- Least Squares Linear Regression：闭式解与梯度下降对比。
- KNN 图像分类器：在 CIFAR-10 或合成 CIFAR-like 图像上比较不同 `K`。
- Softmax 线性分类器：用 SGD + momentum 训练，并可视化学到的类别模板图像。
- SGD 与动量更新：在二维目标函数上展示下降轨迹与 loss 曲线。
- 不同 loss 的计算过程：cross entropy、multiclass SVM hinge、MSE 的逐样本计算与可视化。

## 环境

```powershell
pip install -r requirements.txt
```

当前项目只依赖 `numpy` 和 `matplotlib`，没有使用 `sklearn`、`torch` 或 `tensorflow`。

## 运行方式

如果已经有 CIFAR-10 Python 版本数据，把目录放在：

```text
data/cifar-10-batches-py/
```

然后运行：

```powershell
python src/cifar_classification_demo.py
```

如果希望脚本自动下载官方 CIFAR-10：

```powershell
python src/cifar_classification_demo.py --download-cifar
```

如果暂时没有 CIFAR-10，脚本会自动退回到合成的 CIFAR-like 彩色图像数据，保证所有算法和图都能跑通。也可以显式使用：

```powershell
python src/cifar_classification_demo.py --synthetic
```

快速试跑可以减少样本和训练步数：

```powershell
python src/cifar_classification_demo.py --synthetic --max-train 800 --max-test 200 --linear-steps 300
```

## 主要输出

运行后会在 `outputs/` 生成：

- `least_squares_regression.png`：最小二乘直线拟合、MSE 下降、参数路径。
- `image_data_contact_sheet.png`：图像数据样例。
- `knn_k_comparison.png`：不同 `K` 的准确率和预测对比。
- `linear_training_curves.png`：线性分类器训练 loss 与 accuracy 曲线。
- `linear_classifier_templates.png`：线性分类器学到的 10 类模板图像。
- `sgd_momentum_comparison.png`：SGD 与 momentum 的下降轨迹对比。
- `loss_calculation_demo.png`：不同损失函数计算过程演示。
- `summary.json`：本次运行的关键数值结果。

## 参数示例

```powershell
python src/cifar_classification_demo.py `
  --max-train 5000 `
  --max-test 1000 `
  --knn-k 1,3,5,10 `
  --linear-steps 1200 `
  --learning-rate 0.25 `
  --reg 0.0001
```

真实 CIFAR-10 上，纯线性分类器和 KNN 的准确率不会很高，这是预期现象；本示例重点是展示从零实现、训练流程和可视化，而不是追求 CNN 级别性能。

## 免安装演示页

如果只是想先看交互式可视化，可以直接用浏览器打开：

```text
docs/index.html
```

该页面使用合成 CIFAR-like 小图来演示算法过程；真实 CIFAR-10 的训练、KNN 评估和线性分类器模板图以 Python 脚本输出为准。

## Streamlit Cloud 部署

本项目的主模块可以直接设置为：

```text
src/cifar_classification_demo.py
```

脚本会自动识别 Streamlit 运行时：在 Streamlit Cloud 中显示交互式页面；在本地用 `python` 运行时保持命令行批量导图模式。
