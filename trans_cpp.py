import numpy as np
import os
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats
from scipy import interpolate
import pywt
from PyEMD import CEEMDAN

from units import read_data, fft_func, time_analyse_figture, frequency_analyse_figure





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
        res.append(np.mean(data[lower:upper]))  # 求均值

    return np.array(res[0: new_sample_rate])  # 取1s数据


def turn_speed_func(data_turn, sample_rate):
    '''
    根据脉冲信号的峰值和临近最小值的一半确定阈值横线，用横线拦截每个峰值，得到两个相邻峰值之间的点数，根据采样率和相邻峰之间的点数求得转速
    :param data_turn: 转速信号（脉冲信号），传入list类型
    :param sample_rate: 采样率
    :return: 转速
    '''

    # 计算阈值，拦截所有峰值
    thr = max(data_turn) - ((max(data_turn) - min(data_turn)) / 2)

    peak_index_list = []  # 存放每个大于阈值thr的峰值下标
    for i in range(len(data_turn)):
        if data_turn[i] >= thr:
            peak_index_list.append(i)

    # 计算相邻峰值下标间隔点数
    diff_value_list = []
    for i in range(len(peak_index_list) - 1):
        low = peak_index_list[i]
        high = peak_index_list[i + 1]

        # 采样率很高，完整的峰值大于100
        if abs(high - low) > 100:
            diff_value_list.append((low, high))

    # diff_value_list: [(158, 563)] 格式为list中加入set用切片可以找的对应元素
    point_count = abs(diff_value_list[0][0] - diff_value_list[0][1])
    turn_speed = int(sample_rate / point_count * 60)

    return turn_speed


def freq_tz_func(half_y11, freq_index, axis_turn_freq, multiple_num=1, axis_name='中间轴'):
    '''
    判断啮合频率和转频是否调制
    :param half_y11: 振动数据
    :param freq_index: 啮合频率下表
    :param axis_turn_freq: 某轴转频
    :param multiple_num: （1， 2， 3）
    :param axis_name: 名称
    :return:
    '''

    turn_freq_auto = param_cla.turn_freq_auto  # 自身转频自适应

    error_report = {}
    for multiple_turn in range(1, 4):  # (1,2,3)

        turn_freq_mul = axis_turn_freq * multiple_turn  # 1-3倍输入轴转频
        turn_freq_round = list(range(int(turn_freq_mul - turn_freq_auto),
                                     int(turn_freq_mul + turn_freq_auto)))  # 自身转频自适应，允许在找啮合频率和转频时上下误差为2

        for turn_freq in turn_freq_round:

            left_freq_tz = round(freq_index - turn_freq)  # 相减之后float, 四舍五入
            right_freq_tz = round(freq_index + turn_freq)

            if half_y11[left_freq_tz] > 10 and half_y11[right_freq_tz] > 10:  # 幅值大于10判定为发生调制
                # str.format(), 在字符串中{}的位置添加值
                error = '{}倍啮合频率处出现{}倍{}转频调制'.format(multiple_num, multiple_turn, axis_name)

                # update：dict的更新函数，如果之前有key就跟新value，没有就添加;将故障处和相关信息添加
                error_report.update(
                    {error: [freq_index, left_freq_tz, right_freq_tz]},
                )
                break

    if len(error_report) == 0:
        return {'未检测出异常': [0]}
    else:
        return error_report




def wavelet_packet(datas, wavelet, level, mesh_freq_1, sample_rate):
    '''
    振动数据进行小波包分解（常用3层），并返回所需要的包
    :param datas: 振动数据（一定要是1维，2维就会报错（1000，1）比（1000，） 在数据的表现回多一个括号！！！！！）
    :param wavelet: 小波包名称
    :param level: 分解层数
    :param pack_index: 包index
    :return:
    '''

    # 根据4倍啮合频率保留小波包
    freq_wave_pack = list(range(0, int(sample_rate / 2), int(sample_rate / 2 / (2 ** level + 1))))
    pack_index = []
    for i in range(len(freq_wave_pack)):
        if mesh_freq_1 * 4 < freq_wave_pack[i]:  # 找到4倍啮合频率存在的以及小于4倍的小波包，分析只到3倍，留出空余
            pack_index = freq_wave_pack[0:i + 1]  # 切片左开右闭
            break

    wp = pywt.WaveletPacket(datas, wavelet, 'symmetric', level)
    nodeArr = np.array([node.path for node in wp.get_level(level, 'freq')])  # 获取第3层节点路径数组

    # 降噪确定阈值
    # thr = (np.median(np.abs(results_node[0])) / 0.6745) * (np.sqrt(2 * np.log(len(data))))  # 阈值获取，方式为VisuShrink通用阈值
    # thr = 0.1

    # 定义一个空的小波来接受重构后的信号
    new_wp = pywt.WaveletPacket(data=None, wavelet=wavelet, mode='symmetric')
    # 将所需的小波包找到放入空小波中接收重构小波包，不需要的位置用0填充，要转化为小波类型的0
    for i in range(nodeArr.shape[0]):
        if i < len(pack_index):
            new_wp[nodeArr[i]] = wp[nodeArr[i]]
        else:
            new_wp[nodeArr[i]] = np.zeros_like(wp[nodeArr[i]].data)

    newsign = new_wp.reconstruct(update=True)

    return newsign[:len(datas)]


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
        d = np.diff(signal)
        d1, d2 = d[:-1], d[1:]
        minima = np.nonzero(np.r_[d1 * d2 < 0] & np.r_[d1 < 0])[0] + 1
        maxima = np.nonzero(np.r_[d1 * d2 < 0] & np.r_[d1 > 0])[0] + 1

        # 使用三次样条插值法拟合上包络线和下包络线
        x = np.arange(len(signal))

        y_max = signal[maxima]
        y_min = signal[minima]

        tck_max = interpolate.splrep(maxima, y_max)
        tck_min = interpolate.splrep(minima, y_min)
        upper_envelope = interpolate.splev(x, tck_max)
        lower_envelope = interpolate.splev(x, tck_min)
        # 计算均值线并更新剩余信号和IMF分量
        mean_envelope = (upper_envelope + lower_envelope) / 2

        # 仿柯西停止收敛准则， 经验值0.2～0.3
        cur_residual = residual - mean_envelope
        SD = np.sum(np.abs(residual - cur_residual) ** 2 / cur_residual ** 2)

        if count % 1000 == 0:
            print('count:{}--SD:{}--max(residual):{}'.format(round(count, 2), round(SD, 2), round(np.max(residual), 2)))

        if SD < 0.3:
            print('count:{}--SD:{}--max(residual):{}'.format(round(count, 2), round(SD, 2), round(np.max(residual), 2)))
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


def get_r(x, y):
    '''
    计算两个向量的person相关系数
    :param x: 向量
    :param y: 向量
    :return: 相关值
    '''

    if len(x) == len(y):
        n = len(x)
        sum_xy = np.sum(np.sum(x * y))
        sum_x = np.sum(np.sum(x))
        sum_y = np.sum(np.sum(y))
        sum_x2 = np.sum(np.sum(x * x))
        sum_y2 = np.sum(np.sum(y * y))
        pc = (n * sum_xy - sum_x * sum_y) / np.sqrt((n * sum_x2 - sum_x * sum_x) * (n * sum_y2 - sum_y * sum_y))
        return pc
    else:
        return '长度不匹配！！！！'


def hankel_func(data, data_padd):
    '''
    用于生成hankel矩阵，填充
    :param data: imfs数据，列表类型（list）
    :param data_padd:
    :return: hankel矩阵

     Examples
    --------
    data = [1,2,3,4,5,6,7,8]
    data_padd = [0] + [1,2,3,4,5,6,7]  <==> [0,1,2,3,4,5,6,7]
    [[1 2 3 4 5 6 7 8]
     [2 3 4 5 6 7 8 0]
     [3 4 5 6 7 8 0 1]
     [4 5 6 7 8 0 1 2]
     [5 6 7 8 0 1 2 3]
     [6 7 8 0 1 2 3 4]
     [7 8 0 1 2 3 4 5]
     [8 0 1 2 3 4 5 6]]
    '''

    if type(data) == np.ndarray:
        data = data.tolist()

    hankel_data = []
    for i in range(len(data)):
        temp = data[i:] + data_padd[:i]
        hankel_data.append(temp)

    return np.array(hankel_data)  # 返回hankel矩阵


def analysis_flow(datas, sample_rate, mesh_freq_1):
    '''
    用于特征提取、故障诊断的算法：小波包、ceemdan、svd、诊断函数
    :param datas: 振动数据
    :param sample_rate: 采样率
    :param mesh_freq_1: 啮合频率
    :return: 诊断结果
    '''

    print('时域分析')
    time_analyse_figture(datas)

    # 频域分析
    print('频域分析')
    freqs, half_y = fft_func(datas, sample_rate)
    frequency_analyse_figure(freqs, half_y)

    # 小波包分解
    print('小波包分解')
    new_sign = wavelet_packet(datas, param_cla.wavelet_pack, param_cla.wave_level, mesh_freq_1, sample_rate)

    pd.DataFrame(datas).to_csv('heavy_data.csv', index=False)

    # print('ceemdan分解')
    # # c++代码
    # # imf = emd_c(new_sign)
    # imfs_c = ceemda_c(new_sign, noise_seed=42,)

    print('ceemdan分解')
    # ceemdan分解
    ceemdan = CEEMDAN()
    ceemdan.ceemdan(new_sign)
    imfs, res = ceemdan.get_imfs_and_residue()  # 库中自带函数获取imfs值

    # 绘制imf的corr和ks
    print('绘制imf的corr和ks')
    # 绘制 imf相关系数图和峰度值图
    corr_list = []
    kur_list = []
    for i in imfs:
        # 计算相关系数
        corr_list.append(get_r(new_sign, i))
        # # 计算每个imfs的峰度值
        kur_list.append(stats.kurtosis(i, bias=False))  # 计算峰度值
        # kur_list.append(calc_stat(i)) # 计算峰度值

    # 根据corr和ks判断阈值
    corr_df = pd.DataFrame(corr_list, columns=['corr'])
    corr_df['diff'] = np.abs(corr_df.shift(-1) - corr_df)

    kur_df = pd.DataFrame(kur_list, columns=['kur'])
    kur_df['diff'] = np.abs(kur_df.shift(-1) - kur_df)

    for i in range(len(imfs) - 1):

        corr_diff = corr_list[i + 1] - corr_list[i]
        kur_diff = kur_list[i + 1] - kur_list[i]
        if (corr_diff > 0 and corr_diff < 0.1) and (kur_diff > 0 and kur_diff < 5):
            param_cla.ceemdan_thr = i

    # ceemdan的imf信号重构
    print('ceemdan的imf信号重构')
    start_flag = 0
    end_flag = param_cla.ceemdan_thr + 1
    new_imf_data = np.sum(imfs[start_flag:end_flag, :], axis=0)  # 将前8个imfs相加求和

    print('奇艺值分解')
    '''
    svd 测试数据
    # 创建一个矩阵  
    A = np.array([[1, 2], [3, 4], [5, 6]])  

    # 使用numpy的svd函数  
    U, S, VT = np.linalg.svd(A)  

    # 重构矩阵  
    A_reconstructed = np.dot(U, np.dot(np.diag(S), VT))  

    # 检查重构的矩阵是否与原始矩阵相等， 也可以直接输出 A_reconstructed
    print(numpy.allclose(A, A_reconstructed))  # 应输出 True

    '''
    # 构建hankel矩阵
    imf_hankel = hankel_func(new_sign, [0] + list(new_sign[:-1]))  # hankel矩阵
    # imf_hankel = hankel_func(new_imf_data,  [0] + list(new_imf_data[:-1]))  # hankel矩阵

    U, Sigma, VT = np.linalg.svd(imf_hankel)  # svd函数

    svd_head = param_cla.svd_head
    reconstruct_svd = U[:, :svd_head].dot(np.diag(Sigma[:svd_head])).dot(VT[:svd_head, :])
    res_sig = reconstruct_svd[0, :]

    return new_imf_data, res_sig
    # return res_sig



def error_examing(final_data, mesh_freq_1, middle_turn_freq, input_turn_freq, sampling_rate):
    '''
    根据啮合频率和转频进行故障诊断，啮合频率和齿轮转频发生调制则发生故障
    :param final_data: 特征处理后的振动数据
    :param mesh_freq_1: 输入轴和中间轴啮合频率
    :param middle_turn_freq: 中间轴转频
    :param input_turn_freq: 输入轴转频
    :param sampling_rate: 采样率
    :return: 诊断结果
    '''

    freqs11, half_y11 = fft_func(final_data, sampling_rate=sampling_rate)  # 处理后的数据通过频普的啮合频率和转频判断故障
    # frequency_analyse_figure(freqs11, half_y11)

    mesh_freq_auto = param_cla.mesh_freq_auto  # 根据啮合频率上下浮动5个数据点找到峰值
    turn_freq_auto = param_cla.turn_freq_auto  # 自身转频自适应

    all_error = []
    for multiple in range(1, 4):

        m_freq = mesh_freq_1 * multiple
        # 根据啮合频率上下浮动5个数据点找到峰值，再去找变频带中的转频，后续可能需要判断啮合频率峰值大小
        temp_data = half_y11[(int(m_freq) - mesh_freq_auto):(int(m_freq) + mesh_freq_auto + 1)]
        amp_value = temp_data.max()  # 啮合频率

        if amp_value < 10:
            pass

        freq_index = np.where(half_y11 == amp_value)[0][0]  # 啮合频率下标

        # 查询边频带中的啮合频率和转频调制(输入轴转频/中间轴转频)
        input_error = freq_tz_func(half_y11, freq_index, input_turn_freq, multiple_num=multiple, axis_name='输入轴')
        middle_error = freq_tz_func(half_y11, freq_index, middle_turn_freq, multiple_num=multiple, axis_name='中间轴')

        all_error.append(middle_error)
        all_error.append(input_error)

    # 去除两次中为检测异常的结果，返回所有出现调制的结果（没有啮合频率和转频的调制的检测结果不应该放入结果返回）
    res = []
    for temp_dict in all_error:
        for i in temp_dict.keys():
            if i != '未检测出异常':
                res.append({i: temp_dict[i]})

    return res



def analyse_auto_cpp(data_time, data_speed, sample_rate, save_path, param_cla):
    '''
    诊断流程
    :param data_time: 振动信号数据 DataFrame
    :param data_speed: 转速信号数据
    :param sample_rate: 采样率
    :return: 诊断结果
    '''

    # 数据下采样
    new_sample_rate = 10240
    if sample_rate > 30000:
        # data_time.values: dataframe类型转到array类型
        data_time = data_downsampling(data_time.values, sample_rate, new_sample_rate)
        sample_rate = new_sample_rate

    elif data_time.shape[0] > new_sample_rate and data_time.shape[0] < 30000:  # 30k自定义
        # reshape: numpy里的 array纬度的转换，将二维数组[[]]转换为1维[](去除一个括号)； [[1,2,3,4,5]] --》[1,2,3,4,5]
        data_time = data_time[0:new_sample_rate].values.reshape(-1)  # 20480的数据为采样率10240 2s数据，取1s

    # 计算转速
    try:
        turn_speed = turn_speed_func(list(data_speed.values), sample_rate)
    except:
        turn_speed = 1500

    # 检测时域信号，区分正常数据和断齿数据的方差比
    data_mean = np.mean(data_time)  # 求均值 sum(data_time) / len(data_time)
    data_time_var = sum([pow((i - data_mean), 2) for i in data_time]) / (len(data_time) - 1)  # 方差

    normal_var = 0.00665  # 基于负一层齿轮箱测试数据得出正常齿轮箱的方差值
    if data_time_var / normal_var >= 15:
        plt.figure(figsize=(10, 7))
        plt.plot(data_time)
        plt.title('断齿')
        plt.savefig(os.path.join(save_path, 'picture/{}.jpg'.format('断齿')))
        # plt.show()
        plt.close()

        return ['断齿']

    # 计算各轴转频和啮合频率
    input_turn_freq = round(turn_speed / 60, 2)
    middle_turn_freq = round(input_turn_freq * (param_cla.gear_input_axis / param_cla.gear_middle_axis_max), 2)
    # output_turn_freq = round(middle_turn_freq * (param_cla.gear_middle_axis_min / param_cla.gear_output_axis), 2)
    mesh_freq_1 = round(input_turn_freq * param_cla.gear_input_axis, 2)
    # mesh_freq_2 = round(output_turn_freq * param_cla.gear_output_axis, 2)

    work_condi = str(turn_speed) + '_'
    print(work_condi)

    imf_s, svd_s = analysis_flow(data_time, sample_rate, work_condi, mesh_freq_1)  # 特征处理流程

    all_error = error_examing(svd_s, mesh_freq_1, middle_turn_freq, input_turn_freq, sample_rate)  # 诊断

    # all_error_svd返回列表长度为0则没有检测结果，说明svd分解后可能去除了有效信息，用imf再次做检测返回
    if len(all_error) == 0:
        print('all_error长度为0，重新诊断')
        all_error = error_examing(imf_s, mesh_freq_1, middle_turn_freq, input_turn_freq, sample_rate)

    # 诊断定位展示，展示200个点的图
    rulur = 200
    plt.figure(figsize=(10, 7))
    # plt.plot(imf_s)
    for dict_err in all_error:
        for i in dict_err.keys():
            print(dict_err[i])
            engang_freq = dict_err[i][0]
            plt.plot(list(range(engang_freq - rulur, engang_freq + rulur)),
                     imf_s[engang_freq - rulur: engang_freq + rulur])
            plt.axvline(x=engang_freq, color='r')
            plt.axvline(x=dict_err[i][1], color='g')
            plt.axvline(x=dict_err[i][2], color='g')
            plt.title(i)
            plt.savefig(os.path.join(save_path, 'picture/{}.jpg'.format(i)))
    # plt.show()
    plt.close()

    return all_error


class parameter_change:
    # 小波包参数
    wavelet_pack = 'db4'
    wave_level = 3

    # ceemdan参数
    ceemdan_thr = 8  # imfs重构：自适应选择阈值逻辑还需测试，暂定8

    # svd 参数
    svd_head = 100  # 奇艺值取前100个向量并还原

    # 诊断参数
    mesh_freq_auto = 5  # 根据啮合频率上下浮动5个数据点找到峰值
    turn_freq_auto = 2  # 自身转频自适应

    # 齿轮箱基本参数
    gear_input_axis = 20  # 平行轴齿轮箱传动轴齿数
    gear_middle_axis_max = 79  # 平行轴齿轮箱中轴1齿数
    gear_middle_axis_min = 17  # 平行轴齿轮箱中轴2齿数
    gear_output_axis = 83  # 平行轴齿轮箱输出轴齿数


if __name__ == '__main__':


    orgin_path = '/Users/xinliu/XJKJ/负一层实验室/齿轮箱/B_楼下平行轴齿轮箱数据采集'

    normal_path = '平行轴齿轮箱_20221220_无故障/CSV-无故障__2S_40K_100组_数采盒_1000RPM_100NM/temp_2022-12-20_11-20-56.csv'
    normal_path = os.path.join(orgin_path, normal_path)  #俩字符串拼接

    heavy_waer_path = '平行轴齿轮箱_20221220_齿轮严重磨损故障/CSV-定制齿轮严重磨损故障__2S_40K_100组_数采盒_1500RPM_100NM/temp_2022-12-20_17-32-31.csv'
    heavy_waer_path = os.path.join(orgin_path, heavy_waer_path)

    skip_tooth_path = '平行轴齿轮箱实验20230620_断齿/CSV_数采盒_减速机断齿_1500rpm_100nm_2s_10k_100组/L20230619_2023-06-20_17-05-31.csv'
    skip_tooth_path = os.path.join(orgin_path, skip_tooth_path)


    save_path = '/transform_cpp'


    # 可调参数对象
    param_cla = parameter_change()

    # 断齿采样率为10240，其余40000
    # data, title_info, sample_rate = read_data(skip_tooth_path)
    data, title_info, sample_rate = read_data(normal_path)
    # data, title_info, sample_rate = read_data(heavy_waer_path)


    try:
        data_time = data.loc[:, ['齿轮箱垂直1']]
    except:
        data_time = data.loc[:, ['垂直1']]

    data_speed = 0
    # data_speed = data[['转速']]
    # (data_speed.max() - data_speed.min()) / 2
    # data_speed = abs(data[['转速']])
    # time_analyse_figture(data_speed)

    # final_error = analyse_auto_cpp(data_time, data_speed, sample_rate)
    final_error = analyse_auto_cpp(data_time, data_speed, sample_rate, save_path, param_cla)
    print(final_error)

    print('检测完毕')

