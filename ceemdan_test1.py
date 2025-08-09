import random

import numpy as np
import scipy.interpolate as spi
import matplotlib.pyplot as plt
from scipy import interpolate
from PyEMD import CEEMDAN

from scipy import interpolate
import numpy as np


def emd_c(signal):
    """
    使用EMD算法对信号进行分解，得到一个IMF分量
    Args:
    signal(np.array): 待分解的信号
    Returns:
    np.array: 分解后得到的IMF分量
    """
    # 初始化剩余信号和IMF分量
    residual = signal.copy()
    imf = np.zeros_like(signal)

    while np.max(residual) > 0.01:  # sd
        # 使用scipy.interpolate.UnivariateSpline函数拟合上包络线和下包络线
        u_max = interpolate.UnivariateSpline(residual, signal, k=3, s=0.01)
        u_min = interpolate.UnivariateSpline(residual, -signal, k=3, s=0.01)
        upper_envelope = u_max(np.arange(len(signal)))
        lower_envelope = u_min(np.arange(len(signal)))
        # 计算均值线并更新剩余信号和IMF分量
        mean_envelope = (upper_envelope + lower_envelope) / 2
        residual = residual - mean_envelope
        imf += mean_envelope

    return imf


def emd_c(signal):
    """
    使用EMD算法对信号进行分解，得到一个IMF分量
    Args:
    signal(np.array): 待分解的信号
    Returns:
    np.array: 分解后得到的IMF分量
    """
    # 初始化剩余信号和IMF分量
    residual = signal.copy()
    imf = np.zeros_like(signal)

    while np.max(residual) > 0.01:  # sd
        # 找出信号的所有极值点
        maxima = []
        minima = []
        signal_copy = residual.copy()
        for i in range(1, len(signal_copy) - 1):
            if signal_copy[i - 1] < signal_copy[i] > signal_copy[i + 1]:
                maxima.append(i)
            if signal_copy[i - 1] > signal_copy[i] < signal_copy[i + 1]:
                minima.append(i)
        # 使用三次样条插值法拟合上包络线和下包络线
        x = np.arange(len(signal))
        y_max = np.array(signal)[maxima]
        y_min = np.array(signal)[minima]
        tck_max = interpolate.UnivariateSpline(maxima, y_max)
        tck_min = interpolate.splrep(minima, y_min)
        upper_envelope = interpolate.splev(x, tck_max)
        lower_envelope = interpolate.splev(x, tck_min)
        # 计算均值线并更新剩余信号和IMF分量
        mean_envelope = (upper_envelope + lower_envelope) / 2
        residual = residual - mean_envelope

        imf += mean_envelope

    return imf

def ceemda_c(signal, max_imf=10, noise_seed=None):
    """
    使用CEEMDAN算法对信号进行分解
    Args:
    signal(np.array): 待分解的信号
    max_imf(int): 最大IMF数量，默认为10
    noise_seed(int): 噪声种子，默认为None
    Returns:list: 分解后的IMF列表
    """
    # 初始化IMF列表
    imfs = []
    # 对信号进行EMD分解，得到第一个IMF
    imf = emd_c(signal)
    imfs.append(imf)
    # 迭代分解剩余信号
    residual = signal - imfs[-1]
    for i in range(1, max_imf):
        # 生成自适应噪声
        if noise_seed is not None:
            np.random.seed(noise_seed + i)
        noise = np.random.normal(0, np.std(residual), len(residual))
        # 添加自适应噪声到剩余信号中
        signal_with_noise = residual + noise
        # 对添加噪声后的信号进行EMD分解
        imf = emd_c(signal_with_noise)
        # 将分解得到的IMF加入到IMF列表中
        imfs.append(imf)
        # 更新剩余信号
        residual = residual - imf
    return imfs


##########################################

def emd(signal):
    # 初始化上包络线和下包络线
    upper = max(signal)
    lower = min(signal)
    # 迭代更新上包络线和下包络线，直到它们收敛
    while True:
        # 计算均值线
        mean = (upper + lower) / 2
        # 更新上包络线和下包络线
        upper = max(signal, key=lambda y: abs(y - mean))
        lower = min(signal, key=lambda y: abs(y - mean))
        # 如果上包络线和下包络线的极差小于阈值，则退出循环
        if abs(upper - lower) < 1e-6:
            break
    # 计算IMF分量
    imf = signal - mean
    return imf


def ceeMdan(signal, max_imf, noise_seed):
    # 初始化IMF列表
    imfs = []

    # 对信号进行EMD分解，得到第一个IMF
    imf = emd(signal)
    imfs.append(imf)

    # 迭代分解剩余信号
    residual = signal - imfs[-1]
    for i in range(1, max_imf):
        # 生成自适应噪声
        generator = random.Random(noise_seed + i)
        noise = [generator.uniform(-1, 1) for _ in range(residual.size)]
        # 添加自适应噪声到剩余信号中
        x_with_noise = residual + noise
        # 对添加噪声后的信号进行EMD分解
        imf = emd(x_with_noise)
        # 将分解得到的IMF加入到IMF列表中
        imfs.append(imf)
        # 更新剩余信号
        residual = residual - imf

    # 将IMF列表转换为一维向量并返回
    result = [item for sublist in imfs for item in sublist]
    return result

#################################


def emd(signal):
    upper = np.max(signal)
    lower = np.min(signal)
    mean_upper = np.mean(upper)
    mean_lower = np.mean(lower)
    diff = upper - lower
    iter_num = 0
    while True:
        iter_num += 1
        mean = (mean_upper + mean_lower) / 2
        upper_new = signal - mean + np.random.uniform(-1, 1, len(signal)) * diff / (iter_num + 1)
        lower_new = signal - mean - np.random.uniform(-1, 1, len(signal)) * diff / (iter_num + 1)
        mean_upper_new = np.mean(upper_new)
        mean_lower_new = np.mean(lower_new)
        diff_new = np.max(upper_new) - np.min(lower_new)
        if np.abs(diff - diff_new) < 1e-6 and iter_num >= 100:
            break
        diff = diff_new
        mean_upper, mean_lower = mean_upper_new, mean_lower_new
    imf = signal - mean
    return imf


def ceeMdan(signal, max_imf):
    imfs = []
    residual = signal.copy()
    for i in range(max_imf):
        noise = np.random.normal(0, np.std(residual), len(residual))
        x_with_noise = residual + noise
        imf = emd(x_with_noise)
        imfs.append(imf)
        residual -= imf
    return imfs


##################################################################


def emd(signal):
    if signal.size == 0:
        raise ValueError("Input signal cannot be empty.")
        # 初始化上包络线和下包络线
    upper = max(signal)
    lower = min(signal)
    # 迭代更新上包络线和下包络线，直到它们收敛
    while True:
        # 计算均值线
        mean = (upper + lower) / 2
        # 更新上包络线和下包络线
        upper, lower = max(signal, key=lambda y: abs(y - mean)), min(signal, key=lambda y: abs(y - mean))
        # 如果上包络线和下包络线的极差小于阈值，则退出循环
        if abs(upper - lower) < 1e-6:
            break
            # 计算IMF分量
    imf = signal - mean
    return imf


def ceeMdan(signal, max_imf, noise_seed):

    # 初始化IMF列表
    imfs = []

    # 对信号进行EMD分解，得到第一个IMF
    imf = emd(signal)
    imfs.append(imf)

    # 迭代分解剩余信号
    residual = signal - imfs[-1]
    for i in range(1, max_imf):
        # 生成自适应噪声
        generator = random.Random(noise_seed + i)  # 使用传递的噪声种子
        noise = [generator.uniform(-1, 1) for _ in range(residual.size)]
        # 添加自适应噪声到剩余信号中
        x_with_noise = residual + noise
        # 对添加噪声后的信号进行EMD分解
        imf = emd(x_with_noise)
        # 将分解得到的IMF加入到IMF列表中
        imfs.append(imf)
        # 更新剩余信号
        residual = residual - imf

        # 将IMF列表转换为一维向量并返回
    result = np.array([item for sublist in imfs for item in sublist])  # 使用numpy数组来存储结果，可以提高效率
    return result




if __name__ == '__main__':

    pass

    max_imf = -1

    # Signal options
    N = 500
    tMin, tMax = 0, 2 * np.pi
    T = np.linspace(tMin, tMax, N)

    S = 3 * np.sin(4 * T) + 4 * np.cos(9 * T) + np.sin(8.11 * T + 1.2)

    # Prepare and run EEMD
    trials = 20
    ceemdan = CEEMDAN(trials=trials)

    C_IMFs = ceemdan(S, T, max_imf)
    imfNo = C_IMFs.shape[0]

    # Plot results in a grid
    c = int(np.floor(np.sqrt(imfNo + 2)))
    r = int(np.ceil((imfNo + 2) / c))

    plt.ioff()
    plt.subplot(r, c, 1)
    plt.plot(T, S, "r")
    plt.xlim((tMin, tMax))
    plt.title("Original signal")

    plt.subplot(r, c, 2)
    plt.plot(T, S - np.sum(C_IMFs, axis=0), "r")
    plt.xlim((tMin, tMax))
    plt.title("Residuum")

    for num in range(imfNo):
        plt.subplot(r, c, num + 3)
        plt.plot(T, C_IMFs[num], "g")
        plt.xlim((tMin, tMax))
        plt.title("Imf " + str(num + 1))

    plt.show()
