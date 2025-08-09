# 齿轮箱机理分析系统

## 项目简介

本项目是一个基于Python的齿轮箱故障诊断与机理分析系统，采用多种信号处理和机器学习技术，实现对齿轮箱运行状态的智能监测与故障诊断。

## 主要功能

### 🔧 核心功能
- **振动信号处理**: 时域/频域分析、FFT变换、包络谱分析
- **信号降噪**: 小波包分解、CEEMDAN分解、SVD奇异值分解
- **故障诊断**: 基于啮合频率和转频的调制分析
- **智能分类**: BP神经网络实现故障类型自动识别
- **API接口**: FastAPI提供实时数据处理服务

### 📊 支持的故障类型
- 正常状态
- 轻微磨损
- 中度磨损  
- 严重磨损
- 断齿故障

## 项目结构

```
齿轮箱机理分析/
├── api.py                    # FastAPI接口服务
├── BP.py                     # BP神经网络训练模块
├── BP_inference.py           # BP网络推理模块
├── gearbox_mechanism.py      # 齿轮箱机理分析主程序
├── auxiliary_analysis.py     # 辅助分析工具
├── units.py                  # 工具函数库
├── trans_cpp.py             # C++算法接口
├── ceemdan_test.py          # CEEMDAN分解测试
├── 速度测试.py               # 性能测试
├── bp_data/                 # BP训练数据
├── bp_model/                # 训练好的模型文件
├── gearbox_mechanism/       # 机理分析配置和结果
├── orgin_time_frequency/    # 原始信号时频域图
├── result_time_fft/         # 处理后的时频域结果
├── svd_picture/             # SVD分解结果图
├── wavelet/                 # 小波分析结果
├── test_speed/              # 速度测试结果
└── 断齿test/                # 断齿检测测试图片
```

## 技术特点

### 🛠️ 信号处理技术
- **小波包分析**: 使用db4小波进行3层分解
- **CEEMDAN分解**: 完全集合经验模态分解
- **SVD降噪**: 奇异值分解去噪重构
- **频谱分析**: FFT变换与包络谱提取

### 🧠 机器学习算法
- **BP神经网络**: 3层隐藏层网络结构
- **特征提取**: 时域特征(20维) + 频域特征(5维) + 小波包能量特征
- **数据预处理**: 对数变换 + MinMax归一化

### 📈 诊断策略
- **机理诊断**: 基于啮合频率和转频调制的物理机理
- **智能诊断**: BP神经网络模式识别
- **多层融合**: 时域方差检测 + 频域调制分析 + 深度特征

## 安装与环境

### 依赖环境
```bash
pip install -r requirements.txt
```

### 主要依赖
```
torch>=1.9.0
pandas>=1.3.0
numpy>=1.21.0
matplotlib>=3.4.0
scipy>=1.7.0
scikit-learn>=1.0.0
pywt>=1.1.1
PyEMD>=0.3.3
fastapi>=0.68.0
uvicorn>=0.15.0
```

## 使用说明

### 1. 启动API服务
```bash
python api.py
```
服务将在 `http://localhost:7020` 启动

### 2. 机理分析诊断
```bash
python gearbox_mechanism.py --FeaturePath [数据路径] --SavePath [结果保存路径]
```

### 3. BP网络训练
```bash
python BP_inference.py --FeaturePath [特征数据路径] --SavePath [模型保存路径]
```

### 4. API调用示例
```python
import requests

data = {
    "data": [0.1, 0.2, 0.3, ...],  # 振动数据
    "sample_rate": 10240
}

response = requests.post("http://localhost:7020/calculate_metrics/", json=data)
result = response.json()
```

## 核心算法

### 1. 特征提取流程
```
原始信号 → 小波包分解 → CEEMDAN分解 → IMF重构 → SVD降噪 → 机理诊断
```

### 2. 诊断判据
- **断齿检测**: 时域方差比 > 10倍正常值
- **磨损诊断**: 啮合频率处转频调制强度
- **故障程度**: 调制数量 (≤3:轻微, 3-6:中度, >6:严重)

### 3. 齿轮箱参数
- 输入轴齿数: 20
- 中间轴大齿轮: 79齿  
- 中间轴小齿轮: 17齿
- 输出轴齿数: 83齿

## 数据格式

### 输入数据要求
- 采样率: 10.24kHz (推荐)
- 数据长度: 1秒以上
- 格式: CSV文件，包含振动信号和转速信号
- 通道名称: "垂直1"、"转速"等

### 输出结果
- 故障类型及位置
- 调制频率信息
- 诊断置信度
- 可视化图表

## 性能指标

- **处理速度**: 单个样本 < 5秒
- **诊断准确率**: > 95% (测试集)
- **支持采样率**: 10kHz - 40kHz
- **实时处理**: 支持API实时计算

## 配置文件

### 主要参数配置 (`MainGearBoxMechanism.json`)
```json
{
  "BasicPar": {
    "gear_input_axis": 20,
    "gear_middle_axis_max": 79, 
    "gear_middle_axis_min": 17,
    "gear_output_axis": 83,
    "wavelet_pack": "db4",
    "wave_level": 3,
    "ceemdan_thr": 500,
    "svd_head": 100,
    "mesh_freq_auto": 5,
    "turn_freq_auto": 2
  }
}
```

## 注意事项

1. **数据预处理**: 确保输入数据已去除异常值和噪声
2. **参数调整**: 根据实际齿轮箱参数修改配置文件
3. **模型更新**: 定期使用新数据重训练模型
4. **结果验证**: 建议结合专家经验验证诊断结果

## 开发团队

本项目由齿轮箱故障诊断研究团队开发维护。

## 许可证

本项目采用 MIT 许可证。

## 更新日志

### v1.0.0
- 实现基础的机理分析功能
- 集成BP神经网络诊断
- 提供FastAPI接口服务

### v1.1.0  
- 优化CEEMDAN分解算法
- 增加SVD降噪功能
- 改进诊断准确率

### v1.2.0
- 支持多种齿轮箱参数配置
- 增加实时监测功能
- 优化处理速度

---

**联系方式**: 如有问题或建议，请通过Issues提交或联系开发团队。
