import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import interpolate
from PyEMD import CEEMDAN


def find_extrema_simple(T: np.ndarray, S: np.ndarray):
    """
    Performs extrema detection, where extremum is defined as a point,
    that is above/below its neighbours.

    See :meth:`EMD.find_extrema`.
    """

    # Finds indexes of zero-crossings
    S1, S2 = S[:-1], S[1:]
    indzer = np.nonzero(S1 * S2 < 0)[0]
    if np.any(S == 0):
        indz = np.nonzero(S == 0)[0]
        if np.any(np.diff(indz) == 1):
            zer = S == 0
            dz = np.diff(np.append(np.append(0, zer), 0))
            debz = np.nonzero(dz == 1)[0]
            finz = np.nonzero(dz == -1)[0] - 1
            indz = np.round((debz + finz) / 2.0)

        indzer = np.sort(np.append(indzer, indz))

    # Finds local extrema
    d = np.diff(S)
    d1, d2 = d[:-1], d[1:]
    indmin = np.nonzero(np.r_[d1 * d2 < 0] & np.r_[d1 < 0])[0] + 1
    indmax = np.nonzero(np.r_[d1 * d2 < 0] & np.r_[d1 > 0])[0] + 1

    # When two or more points have the same value
    if np.any(d == 0):
        imax, imin = [], []

        bad = d == 0
        dd = np.diff(np.append(np.append(0, bad), 0))
        debs = np.nonzero(dd == 1)[0]
        fins = np.nonzero(dd == -1)[0]
        if debs[0] == 1:
            if len(debs) > 1:
                debs, fins = debs[1:], fins[1:]
            else:
                debs, fins = [], []

        if len(debs) > 0:
            if fins[-1] == len(S) - 1:
                if len(debs) > 1:
                    debs, fins = debs[:-1], fins[:-1]
                else:
                    debs, fins = [], []

        lc = len(debs)
        if lc > 0:
            for k in range(lc):
                if d[debs[k] - 1] > 0:
                    if d[fins[k]] < 0:
                        imax.append(np.round((fins[k] + debs[k]) / 2.0))
                else:
                    if d[fins[k]] > 0:
                        imin.append(np.round((fins[k] + debs[k]) / 2.0))

        if len(imax) > 0:
            indmax = indmax.tolist()
            for x in imax:
                indmax.append(int(x))
            indmax.sort()

        if len(imin) > 0:
            indmin = indmin.tolist()
            for x in imin:
                indmin.append(int(x))
            indmin.sort()

    local_max_pos = T[indmax]
    local_max_val = S[indmax]
    local_min_pos = T[indmin]
    local_min_val = S[indmin]

    return local_max_pos, local_max_val, local_min_pos, local_min_val, indzer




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
    # imf = np.zeros_like(signal)

    count = 0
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


        if len(maxima) <= 3 or len(minima) <= 3:
            break

        # 使用三次样条插值法拟合上包络线和下包络线
        x = np.arange(len(signal))
        y_max = np.array(signal)[maxima]
        y_min = np.array(signal)[minima]
        tck_max = interpolate.splrep(maxima, y_max)
        tck_min = interpolate.splrep(minima, y_min)
        upper_envelope = interpolate.splev(x, tck_max)
        lower_envelope = interpolate.splev(x, tck_min)
        # 计算均值线并更新剩余信号和IMF分量
        mean_envelope = (upper_envelope + lower_envelope) / 2

        # 仿柯西停止收敛准则， 经验值0.2～0.3
        cur_residual = residual - mean_envelope
        SD = np.sum(np.abs(residual - cur_residual) ** 2 / cur_residual ** 2)

        if count % 100 == 0:
            print('count:{}--SD:{}--max(residual):{}'.format(round(count, 2), round(SD,2), round(np.max(residual), 2)))

        if SD < 0.3:
            # break
            return cur_residual

        residual = cur_residual


        count += 1
        # imf += mean_envelope

    return residual





def ceemda_c(signal, max_imf=10, noise_seed=42):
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
    print('初始化imf')
    imf = emd_c(signal)
    imfs.append(imf)
    # 迭代分解剩余信号
    residual = signal - imfs[-1]
    for i in range(1, max_imf):
        # 生成自适应噪声
        print('----------------------循环第{}个imfs----len(infs):{}-------------------'.format(i, len(imfs)))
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



if __name__ == '__main__':

    max_imf = -1

    # Signal options
    N = 500
    tMin, tMax = 0, 2 * np.pi
    T = np.linspace(tMin, tMax, N)
    signal = 3 * np.sin(4 * T) + 4 * np.cos(9 * T) + np.sin(8.11 * T + 1.2)
    #
    # plt.figure(figsize=(10, 7))
    # plt.axvline(x=T[27], color='r')
    # plt.axvline(x=T[28], color='g')
    # plt.axvline(x=T[29], color='r')
    #
    # plt.axvline(x=T[53], color='r')
    # plt.axvline(x=T[54], color='g')
    # plt.axvline(x=T[55], color='r')
    # plt.plot(T, signal)
    # plt.show()

    # extrema = find_extrema_simple(T, signal)
    # local_max_pos, local_max_val, local_min_pos, local_min_val, _ = extrema

    # Finds local extrema
    d = np.diff(signal)
    d1, d2 = d[:-1], d[1:]
    indmin_t = np.nonzero(np.r_[d1 * d2 < 0] & np.r_[d1 < 0])[0] + 1
    indmax_t = np.nonzero(np.r_[d1 * d2 < 0] & np.r_[d1 > 0])[0] + 1

    # imfs = ceemda_c(signal)

    ceemdan = CEEMDAN()
    imfs = ceemdan(signal, T, max_imf)

    imfNo = np.array(imfs).shape[0]

    # Plot results in a grid
    c = int(np.floor(np.sqrt(imfNo + 2)))
    r = int(np.ceil((imfNo + 2) / c))

    plt.ioff()
    plt.subplot(r, c, 1)
    plt.plot(T, signal, "r")
    plt.xlim((tMin, tMax))
    plt.title("Original signal")

    plt.subplot(r, c, 2)
    plt.plot(T, signal - np.sum(imfs, axis=0), "r")
    plt.xlim((tMin, tMax))
    plt.title("Residuum")

    for num in range(imfNo):
        plt.subplot(r, c, num + 3)
        plt.plot(T, imfs[num], "g")
        plt.xlim((tMin, tMax))
        plt.title("Imf " + str(num + 1))

    plt.show()
