import pandas as pd
import numpy as np
import os
import time
from units import read_data, time_features, fft_func, time_analyse_figture, frequency_features, frequency_analyse_figure

import matplotlib.pyplot as plt
from scipy.signal import hilbert, butter, filtfilt
import warnings
warnings.filterwarnings("ignore")
# 设置显示中文字体
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 设置字体
plt.rcParams["axes.unicode_minus"] = False  # 该语句解决图像中的“-”负号的乱码问题



def enveple_show(data, Fs=10240, save_path=None):

    # 设置采样频率和信号长度
    # Fs采样频率
    # L = 2 ** 11  # 信号长度

    L = data.shape[0]  # 信号长度
    t = np.arange(L) / Fs  # 时间向量

    # # 构建仿真信号
    # x1 = np.cos(2 * np.pi * 100 * t)  # 高频载波信号
    # x2 = 10 * np.cos(2 * np.pi * 0.5 * t)  # 调制信号
    # y = (x1 * x2 + 20)  # 原始信号

    y = data
    # 去均值
    y_detrend = y - np.mean(y)

    # 希尔伯特变换
    Hy = hilbert(y_detrend)
    envelope = np.abs(Hy)

    # 计算傅里叶变换
    freq = np.fft.fftfreq(len(envelope), 1 / Fs)
    P1 = np.abs(np.fft.fft(envelope))

    # 绘制信号和包络谱
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
    ax1.plot(t, y)
    ax1.set_title('信号时域分析')
    ax1.set_xlabel('t/s')
    ax1.set_ylabel('Amplitude')

    # 只取正频率部分绘图
    pos_mask = freq > 0
    ax2.plot(freq[pos_mask], P1[pos_mask])
    ax2.set_title('包络谱')
    ax2.set_xlabel('Frequency/Hz')
    ax2.set_ylabel('Amplitude')

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path)

    # plt.show()
    plt.close()



if __name__ == '__main__':

    start = time.time()

    orgin_path = 'C:/Users/16000/Desktop/新建文件夹/100k-4s'
    data_name = 'REC0700.csv'
    save_dir = 'E:/python_project/pycharm/齿轮箱机理分析/test_speed'
    # df = pd.read_csv(os.path.join(orgin_path, data_name))
    # print(df.head())
    # print(df.tail())
    # print(df.describe())

    df, title_info, sample_rate = read_data(os.path.join(orgin_path, data_name))

    df = df.iloc[:, 0]

    time_save_path = os.path.join(orgin_path, save_dir, 'time_pic.png')
    time_analyse_figture(df, save_path=time_save_path)  # 时域图

    freq_save_path = os.path.join(orgin_path, save_dir, 'freq_pic.png')
    freq_x, fix_y = fft_func(df, sample_rate)
    frequency_analyse_figure(freq_x, fix_y, save_path=freq_save_path)  # 频域图


    # 时域特征、频域特征
    time_fea = time_features(df)
    freq_fea = frequency_features(df, sample_rate)

    # 包络谱
    enveple_save_path = os.path.join(orgin_path, save_dir, 'enveple_pic_1.png')
    enveple_show(df, sample_rate, save_path=enveple_save_path)

    print('总共时间',time.time() - start)