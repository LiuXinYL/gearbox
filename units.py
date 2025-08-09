import numpy as np
import pandas as pd

import os

from scipy.fftpack import fft, ifft
import pywt

import matplotlib.pyplot as plt
import warnings
import datetime
warnings.filterwarnings("ignore")
# 设置显示中文字体
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False # 显示负号


def data_downsampling(data, old_sample_rate, new_sample_rate):

    print('数据下采样')
    datas = np.mean(data.reshape(-1, int(old_sample_rate / new_sample_rate)), axis=1)[: new_sample_rate]
    print('data.shape', datas.shape)

    return datas


def scanfile(scanf_path):
    '''
    获取文件夹下的所有文件名
    :param path:
    :return:
    '''

    # todo 增加对下级文件夹下的子文件提取

    path_list = []
    filelist = os.listdir(scanf_path)
    for filename in filelist:

        if filename[-3:] == 'csv' or filename[-3:] == 'xls' or filename[-4:] == 'xlsx':
            path_list.append(filename)

    try:
        path_list.index('.DS_Store')
        path_list.remove('.DS_Store')
    except:
        print('无隐藏文件')

    try:
        path_list = sorted(path_list, key=lambda x: datetime.datetime.strptime(x[-23: -4].replace('-', ':'), "%Y:%m:%d_%H:%M:%S"))
    except:
        path_list = sorted(path_list, key=lambda x: x.split('_')[0][-4:])


    return path_list



def makir_func(madir_path):
    '''
    创建一个文件夹
    :param madir_path: 文件夹名称
    :return:
    '''
    if os.path.exists(madir_path):
        print('文件夹已存在!')
    else:
        os.mkdir(madir_path)


def read_data(read_path):
    '''
    按照金钻/数采盒两种不同的采集设备读取数据
    :param data_path_list: 数据路径
    :param equi_type: 采集数据的设备类型
    :return: 返回datafrtame
    '''

    try:

        # print('数采盒')
        # 读取数据，初始化列名
        df = pd.read_csv(read_path, skiprows=3)

        # 获取列名
        title_info = df.iloc[0].values[1:]

        # 获取采样率
        sample_rate = int(df.iloc[1, 1])

        # 截取采样率对齐的数据长度
        # end_sample = int(df.shape[0] / sample_rate) * sample_rate
        # df = df.iloc[15:end_sample+15, 1:]

        df = df.iloc[15:, 1:]

        if type(df) == pd.DataFrame:

            df.columns = [title_info]
            # 数据类型转换, 数据采集时数据类型可能不对
            for i in df.columns.to_list():
                df[i] = df[i].astype(np.float32)

        elif type(df) == pd.Series:
            df.name = title_info
            df = df.astype(np.float32)

        df.reset_index(drop=True, inplace=True)

        return df, title_info, sample_rate


    except:

        try:
            del df
        except:
            print('无df')
        # print('晶钻')

        # 读取数据，初始化列名
        df = pd.read_csv(read_path)
        df.reset_index(inplace=True, drop=True)
        df = df.iloc[:, 1:]
        # 获取列名
        title_info = df.iloc[5, ].values.tolist()

        # 获取采样频率 单位hz
        sample_rate = df.iloc[6, 1]
        sample_frequency = int(str(sample_rate).split('H')[0])

        # 截取采样率对齐的数据长度
        # end_sample = int(df.shape[0] / sample_frequency) * sample_frequency
        # df = df.iloc[15:end_sample+15, 1:]
        df = df.iloc[15:, ]

        # 数据类型转换
        if type(df) == pd.DataFrame:

            df.columns = title_info

            for i in df.columns:
                df[i] = df[i].astype(np.float32)

        elif type(df) == pd.Series:
            df.name = title_info
            df = df.astype(np.float32)

        df.reset_index(drop=True, inplace=True)

        return df, title_info, sample_frequency



def time_analyse_figture(data, start_point=None, end_point=None, title='未传输', save_path=None):


    if start_point != None or end_point != None:
        data = data.iloc[start_point:end_point]

    print('data.shape', data.shape)
    print('时域图')
    plt.figure(figsize=(10, 6))

    if type(data) == pd.DataFrame:
        title = data.columns[0]
    elif type(data) == pd.Series:
        title = data.name


    plt.plot(list(range(len(data))), data, c='g', label=title)  # 0Mpa正常图
    # plt.title('{}'.format(title))
    plt.xlabel('样本数量')  # 设置第一个子图的x轴标签
    plt.ylabel('幅值')  # 设置第一个子图的y轴标签
    plt.grid(True, linestyle="--", alpha=0.5)
    # plt.legend(loc='upper left')
    plt.tight_layout()  # 使子图适应作图区域避免坐标轴标签信息显示混乱

    if save_path is not None:
        plt.savefig(save_path)

    # plt.show()
    plt.close()



def frequency_analyse_figure(freqs, half_y, title='未传输', save_path=None):

    # print('频域分析')

    plt.figure(figsize=(10, 6))

    plt.plot(freqs, half_y, c='g', label=title)  # 0Mpa正常图
    # plt.title('{}'.format(title))
    plt.xlabel('频率')  # 设置第一个子图的x轴标签
    plt.ylabel('幅值')  # 设置第一个子图的y轴标签
    plt.grid(True, linestyle="--", alpha=0.5)
    # plt.legend(loc='upper left')
    plt.tight_layout()  # 使子图适应作图区域避免坐标轴标签信息显示混乱

    if save_path is not None:
        plt.savefig(save_path)

    plt.close()
    # plt.show()



def fft_func(data, sampling_rate):

    # 快速傅里叶变换
    y = 0
    if type(data) == pd.DataFrame:
        y = list(data.values.reshape(-1))
    elif type(data) == pd.Series:
        y = data.to_list()
    elif type(data) == np.ndarray:
        y = data.tolist()
    elif type(data) == list:
        y = data

    sampling_count = len(y)
    freqs = np.linspace(0, int(sampling_rate / 2), int(sampling_count / 2))

    fft_y = fft(y)
    fft_y = np.abs(fft_y)  # 幅值修正
    fix_y = fft_y[range(int(sampling_count / 2))] / sampling_count * 2  # 幅值修正

    return freqs, fix_y




def frequency_features(df, sampling_rate):

    N = df.shape[0]
    freqs, fft_values = fft_func(df, sampling_rate)

    ps_values = fft_values ** 2 / N  # 功率谱

    FC = np.sum(np.multiply(fft_values, ps_values)) / np.sum(ps_values)
    MSF = np.sum(np.multiply(fft_values ** 2, ps_values)) / np.sum(ps_values)
    RMSF = np.sqrt(MSF)
    VF = np.sum((np.multiply(fft_values, ps_values) - ps_values.mean()) ** 2) / np.sum(fft_values);
    RVF = np.sqrt(VF)


    data = np.array(
        [[
            FC, MSF, RMSF, VF, RVF,
        ]]
    )
    df_frequency = pd.DataFrame(
        data=data,
        columns=[
            '重心频率', '均方频率', '均方根频率', '频率方差', '频率标准差',
        ],

    )


    return  df_frequency




def time_features(data):  # 提取时域特征

    f_sum = np.sum(data)  # 总能量
    f_max = np.max(data)  # 最大值
    f_min = np.min(data)  # 最小值
    f_pk = f_max - f_min  # 极差
    f_p = np.max(np.abs(data))  # 峰值

    f_avg = np.mean(data)  # 平均值
    f_var = np.var(data)  # 方差
    f_std = np.std(data)  # 标准差

    f_rms = np.sqrt(np.sum(np.power(data, 2)) / data.shape[0])  # 均方根
    f_R = pow(np.sum(np.sqrt(np.abs(data))) / data.shape[0], 2)  # 方根幅值

    f_avg1 = np.mean(np.abs(data))  # 整流平均值

    f_sk = np.sum(((data - f_avg) ** 3)) / data.shape[0] / (f_std ** 3)  # 偏度(斜度)因子
    f_ku = np.sum(((data - f_avg) ** 4)) / data.shape[0] / (f_std ** 4)  # 峭度因子

    c = f_pk / f_rms  # 峰值因子
    xr = np.mean(np.sqrt(abs(data))) ** 2
    L = f_pk / xr  # 裕度因子
    s = f_rms / f_avg1  # 波形因子

    #20230406新写
    w = np.sum(((data - f_avg) ** 3)) / data.shape[0]/(f_rms ** 3)  # 歪度指标
    ku = np.sum(((data - f_avg) ** 4)) / data.shape[0]/(f_rms ** 4)  # 峭度指标
    cl = np.max(np.abs(data))/xr  # 裕度指标
    cf = f_max/f_rms  # 峰值指标
    If = f_max/np.abs(f_avg)  # 脉冲因子


    datas = np.array(
        [[
            f_sum, f_max, f_min, f_pk, f_p, f_avg, f_var, f_std, f_rms, f_R, f_sk, f_ku,
            c, L, s, w, ku, cl, cf, If,
        ]]
    )

    df_time = pd.DataFrame(
        data=datas,
        columns=[
            '总能量', '最大值', '最小值', '极差', '峰值', '平均值', '方差', '标准差', '均方根', '方根幅值',
            '偏度因子', '峭度因子', '峰值因子', '裕度因子', '波形因子', '歪度指标', '峭度指标',
            '裕度指标', '峰值指标', '脉冲因子',
        ],

    )

    return df_time


def wp_energy(data, wavelet, level):

    wp = pywt.WaveletPacket(data=data, wavelet=wavelet, mode='symmetric', maxlevel=level)  # 选用db1小波，分解层数为3

    energy = []  # 第n层所有节点的能量特征
    node_path_list = [node.path for node in wp.get_level(level, 'freq')]
    for node in node_path_list:
        energy.append(pow(np.linalg.norm(wp[node].data, ord=None), 2))

    columns = ['wp_{}'.format(i+1) for i in range(len(node_path_list))]

    wp_df = pd.DataFrame(
        data=np.array([energy]),
        columns=columns,
    )

    return wp_df



