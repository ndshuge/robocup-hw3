# HW3 边缘检测与角点检测

环境：Python 3.10、NumPy、OpenCV、Matplotlib。

## 文件结构
- hw3.py：四种算法及结果图生成
- test_hw3.py：使用简单图像进行测试
- sudoku.png：OpenCV 示例图片，来源 https://github.com/opencv/opencv/blob/4.x/samples/data/sudoku.png
- results/：实验结果

## 算法
1. Sobel：使用 3×3 梯度模板逐点计算 x、y 方向梯度。
2. Canny：高斯平滑、Sobel、非极大值抑制、双阈值和滞后连接，未调用 cv2.Canny。
3. Harris：计算梯度乘积和平滑后的响应 R，筛选局部极大值标记角点，未调用 cv2.cornerHarris。
4. 直方图均衡化：统计灰度频数，计算累计分布并映射像素，未调用 cv2.equalizeHist。

## 运行
```
pip install -r requirements.txt
python hw3.py
python -m unittest test_hw3 -v
```

![Sobel](results/sobel.png)
![Canny](results/canny.png)
![Harris](results/harris.png)
![均衡化](results/equalize.png)
![直方图](results/histograms.png)

测试结果：4 项通过。示例图检测到 8514 个边缘像素、293 个角点候选。

说明：本次代码及实验整理使用了 AI 辅助，实验图与测试结果来自实际运行。
