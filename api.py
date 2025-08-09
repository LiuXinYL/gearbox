import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert, butter, filtfilt
import warnings
from fastapi import FastAPI
import json
from units import time_features, fft_func, time_analyse_figture, frequency_features, frequency_analyse_figure

warnings.filterwarnings("ignore")
# 设置显示中文字体
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 设置字体
plt.rcParams["axes.unicode_minus"] = False  # 该语句解决图像中的“-”负号的乱码问题

app = FastAPI()


def enveple_show(data, Fs=10240):
    L = data.shape[0]  # 信号长度
    t = np.arange(L) / Fs  # 时间向量
    y = data
    # 去均值
    y_detrend = y - np.mean(y)
    # 希尔伯特变换
    Hy = hilbert(y_detrend)
    envelope = np.abs(Hy)
    # 计算傅里叶变换
    freq = np.fft.fftfreq(len(envelope), 1 / Fs)
    P1 = np.abs(np.fft.fft(envelope))
    return freq, P1


@app.post("/calculate_metrics/")
async def calculate_metrics(request: dict):
    try:
        # 从 JSON 数据中获取原始数据
        df = pd.Series(request["data"])
        sample_rate = request.get("sample_rate", 10240)

        # 时域图
        # time_analyse_figture 函数可能会保存图片，这里可以根据需求调整
        # time_save_path = "time_pic.png"
        # time_analyse_figture(df, save_path=time_save_path)

        # 频域图
        freq_x, fix_y = fft_func(df, sample_rate)
        # freq_save_path = "freq_pic.png"
        # frequency_analyse_figure(freq_x, fix_y, save_path=freq_save_path)

        # 时域特征、频域特征
        time_fea = time_features(df)
        freq_fea = frequency_features(df, sample_rate)

        # 包络谱
        freq, P1 = enveple_show(df, sample_rate)

        # 准备返回的 JSON 数据
        result = {
            "time_features": time_fea,
            "frequency_features": freq_fea,
            "envelope_spectrum_freq": freq.tolist(),
            "envelope_spectrum_amplitude": P1.tolist()
        }

        return result
    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=7020)
