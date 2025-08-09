import os.path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from units import scanfile, read_data
from units import fft_func


def data_downsampling(data, old_sample_rate, new_sample_rate):
    '''
    数据下采样
    :param data: 向量
    :param old_sample_rate: 当前采样率
    :param new_sample_rate: 目标采样率
    :return: 采样后的数据
    '''

    percentage = int(old_sample_rate / new_sample_rate)
    second = len(data) / old_sample_rate
    # 根据data的下标数量，每间隔percentage生成index, 例如：data长度10，percentage为2，则可生成间隔为2的5个数字
    index_list = list(range(0, len(data), percentage))

    res = []
    for i in range(len(index_list) - 1):
        lower = index_list[i]
        upper = index_list[i + 1]
        res.append(np.mean(data[lower:upper]))  #求均值

    return np.array(res[0: new_sample_rate])  # 取1s数据


def down_sample(data_time, sample_rate):

    # 数据下采样
    new_sample_rate = 10240
    if sample_rate > 30000:
        data_time = data_downsampling(data_time.values, sample_rate, new_sample_rate)
        sample_rate = new_sample_rate

    elif data_time.shape[0] > new_sample_rate and data_time.shape[0] < 30000:  # 30k自定义
        data_time = data_time[0:new_sample_rate].values.reshape(-1)  # 20480的数据为采样率10240 2s数据，取1s

    return data_time



if __name__ == '__main__':

    orgin_path = '/Users/xinliu/XJKJ/负一层实验室/齿轮箱/B_楼下平行轴齿轮箱数据采集'

    yzms = '平行轴齿轮箱_20221220_齿轮严重磨损故障/CSV-定制齿轮严重磨损故障__2S_40K_100组_数采盒_1500RPM_100NM'
    zc = '平行轴齿轮箱_20221220_无故障/CSV-无故障__2S_40K_100组_数采盒_1500RPM_100NM'
    dc = '平行轴齿轮箱实验20230620_断齿/CSV_数采盒_减速机断齿_1500rpm_100nm_2s_10k_100组'

    yzms_list = scanfile(os.path.join(orgin_path, yzms))
    zc_list = scanfile(os.path.join(orgin_path, zc))
    dc_list = scanfile(os.path.join(orgin_path, dc))

    for i in range(len(yzms_list)):

        yzms_path = os.path.join(orgin_path, yzms, yzms_list[i])
        zc_path = os.path.join(orgin_path, zc, zc_list[i])
        dc_path = os.path.join(orgin_path, dc, dc_list[i])

        yzms_data, _, _ = read_data(yzms_path)
        zc_data, _, _ = read_data(zc_path)
        dc_data, _, _ = read_data(dc_path)

        yzms_data = down_sample(yzms_data['垂直1'], 40000)
        zc_data = down_sample(zc_data['垂直1'], 40000)
        dc_data = down_sample(dc_data['齿轮箱垂直1'], 10240)

        # 频域分析
        print('频域分析')
        yzms_freqs, yzms_y = fft_func(yzms_data, 10240)
        zc_freqs, zc_y = fft_func(zc_data, 10240)
        dc_freqs, dc_y = fft_func(dc_data, 10240)

        start_num = 0
        end_nums = 2000
        plt.figure(figsize=(15, 7))
        # plt.subplot(131)
        # plt.plot(yzms_freqs[start_num:end_nums], yzms_y[start_num:end_nums])
        #
        # plt.subplot(132)
        # plt.plot(zc_freqs[start_num:end_nums], zc_y[start_num:end_nums])
        #
        # plt.subplot(133)
        plt.plot(dc_freqs[start_num:end_nums], dc_y[start_num:end_nums])

        plt.savefig('/Users/xinliu/PycharmProjects/齿轮箱机理分析/断齿test/dc_{}'.format(i+1))
        plt.close()
        # plt.show()


