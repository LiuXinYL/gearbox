import json
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

import os
import multiprocessing
import argparse

from xml.etree import ElementTree as et
import xml.dom.minidom as minidom


#搭建网络
class BP(nn.Module):

    def __init__(self, input_size, hidden1_size, hidden2_size, hidden3_size, output_size):
        super().__init__()
        self.hidden1 = nn.Linear(input_size, hidden1_size)
        self.hidden2 = nn.Linear(hidden1_size, hidden2_size)
        self.hidden3 = nn.Linear(hidden2_size, hidden3_size)
        self.output = nn.Linear(hidden3_size, output_size)

    def forward(self, x_data):

        x1 = nn.functional.relu(self.hidden1(x_data))
        x2 = nn.functional.relu(self.hidden2(x1))
        x3 = nn.functional.relu(self.hidden3(x2))
        result = self.output(x3)
        result = nn.functional.softmax(result)

        return result


def show_train_picture(loss, pred, label, save_path, loss_picture_name, pred_picture_name):

    print('draw')
    plt.figure(figsize=(10, 7))
    plt.plot(loss)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.xlabel('Nums')
    plt.ylabel('LossValue')
    plt.title('ModelLoss')
    plt.legend(loc='best')
    plt.savefig(os.path.join(save_path, loss_picture_name))
    plt.close()

    if type(label) == torch.Tensor:
        label = label.numpy()

    if pred.shape[0] > 150:
        pred = pred[: int(pred.shape[0] * 0.3)]
        label = label[: int(label.shape[0] * 0.3)]

    plt.figure(figsize=(10, 7))
    plt.scatter(list(range(len(pred))), pred, c='r', marker='x', label='pred')
    plt.scatter(list(range(len(label))), label, c='None', edgecolors='g', marker='o', s=100, label='labels')
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.xlabel('Nums')
    plt.ylabel('FaultType')
    plt.title('Pred-Label-Comparison')
    plt.legend(loc='best')
    plt.savefig(os.path.join(save_path, pred_picture_name))
    plt.close()


def train_model(data, bp_par, model_name, save_path):

    df = data.reset_index(drop=True)

    Y = df['Label']
    df.drop(columns=['Label'], inplace=True)
    X = df
    # 分割训练集和测试集
    train_x, test_x, train_y, test_y = train_test_split(X, Y, shuffle=True, test_size=0.3, random_state=888)

    # 特征归一化
    # 部分特征量纲过于大，将特征放入log函数缩放
    train_x = np.where(train_x < 0, np.log(1 + np.abs(train_x)) * -1, np.log(1 + np.abs(train_x)))
    maxmin_scaler = MinMaxScaler()  # 最大最小归一化
    train_x = maxmin_scaler.fit_transform(train_x)

    model = BP(
        bp_par['input_size'],
        bp_par['en_hidden1_size'],
        bp_par['en_hidden2_size'],
        bp_par['de_hidden1_size'],
        bp_par['output_size']
    )

    x_data = torch.tensor(train_x, dtype=torch.float32)
    y_data = torch.tensor(train_y.values, dtype=torch.float32)

    lr = 0.001
    epochs = 5000
    device = "cpu"

    loss_func = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    model = model.to(device)
    loss_func = loss_func.to(device)

    loss_list = []
    for epoch in range(epochs):

        x = x_data.to(device, dtype=torch.float32)
        y = y_data.to(device, dtype=torch.long)

        pred = model(x)

        loss = loss_func(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_list.append(loss.cpu().detach().numpy().tolist())
        if epoch % 100 == 0:
            print(
                f'[Epoch {epoch + 1}] loss: {loss:.4f}'
            )

    print('save model')
    torch.save(model.state_dict(), os.path.join(save_path, model_name))

    parameter_dict = {}
    for i in range(len(model.state_dict())):
        parameter_dict.update(
            {list(model.state_dict().keys())[i]: list(model.state_dict().values())[i].numpy().tolist()}
        )

    json_parameters = json.dumps(parameter_dict)
    with open(os.path.join(args.SavePath, 'MainBPDiagDll_net.json'), "w") as f:
        f.write(json_parameters)

    print('train finish!')

    print('pred train data')
    train_data_pred = model(x_data.to(device, dtype=torch.float32))
    train_data_pred = train_data_pred.detach().numpy().argmax(1)

    # accuracy_score(train_data_pred, y_data)

    return model, loss_list, train_data_pred, y_data



def deal_label_list(label_name):

    label_name_list = label_name.split('_')
    label_list = [int(name.split(':')[0]) for name in label_name_list]

    return label_name_list, label_list


def deal_feature_list(data_path, input_name):

    data_path_list = data_path.split(';')
    channel_list = input_name.split('_')

    data_list = []
    json_col = []
    data_name_list = []
    for path in data_path_list:

        name = path.split('/')[-1].split('.')[0]  # 文件名
        data_name_list.append(name)

        temp_data = pd.read_csv(path)

        col_list = []
        # 通道数据列筛选
        for channel in channel_list:
            col_list += [col for col in temp_data.columns.to_list() if "{}_".format(channel) in col]

        json_col.append({"0": col_list})  # 保存模型训练数据通道，用于推理

        temp = temp_data[col_list]  # 原始数据不动，切片存入数据列表
        data_list.append(temp)
    data_list.append(temp_data[["Label"]])

    data = pd.concat(data_list, axis=1)
    return data, data_name_list, json_col


def XmlWrite(DICT, SavePath='./ '):

    # 创建根节点
    root = et.Element('Algorithms')

    # 添加子节点
    student1 = et.SubElement(root, 'dll')
    student2 = et.SubElement(root, 'inputData')
    student3 = et.SubElement(root, 'algorithmOutputs')
    student4 = et.SubElement(root, 'inputInts')
    student5 = et.SubElement(root, 'inputReals')
    student6 = et.SubElement(root, 'inputChars')
    student7 = et.SubElement(root, 'inputReals')
    student8 = et.SubElement(root, 'inputModels')

    Data = DICT

    # outputnumber = Data['OutputCount']
    modelpar = Data['model_par']

    et.SubElement(student3, 'algorithmOutputs argId="0" name="诊断结果" osacbmDataType="int"')

    for i in range(0, len(modelpar)):
        string = 'inputModels argId="' + str(i) + '" name="模型文件' + str(i) + '" desc="" bVariable="0" value="' + \
                 modelpar[i] + '"'
        et.SubElement(student8, string)

    # 将根目录转化为树行结构
    rough_str = et.tostring(root, 'utf-8')
    # 格式化
    reparsed = minidom.parseString(rough_str)
    new_str = reparsed.toprettyxml(indent='\t')
    with open(os.path.join(SavePath, 'CombineAlg.xml'), 'w', encoding='utf-8') as f:
        # 保存
        f.write(new_str)
        f.close()


if __name__ == '__main__':

    # feature_path = './bp_data/bp_data_垂直1_3classes.csv'  # 数据文件目录，由程序传入
    feature_path = './bp_data/TimeFeatureDll(1).csv'  # 数据文件目录，由程序传入
    save_path = 'bp_model'  # 可执行文件存储位置，由程序传入
    label_str = "0:正常_1:严重磨损_2:断齿"  # 由程序传入

    input_name = '0_1_2'
    model_name = 'BPTrain_net.pth'
    pred_picture_name = 'PredictImage'
    loss_picture_name = 'LossImage'

    multiprocessing.freeze_support()  # 打包exe防止多进程被调用导致内存溢出
    parser = argparse.ArgumentParser(description='BP train')

    parser.add_argument("--InputName", type=str, default=input_name, help="InputName")  # 通道名称，用来获取通道数据
    parser.add_argument("--FeaturePath", type=str, default=feature_path, help="FetureAbsPath")  # 数据文件目录，由程序传入
    parser.add_argument("--SavePath", type=str, default=save_path, help="=SaveOtherPath")  # 可执行文件存储位置，由程序传入
    parser.add_argument("--LabelName", type=str, default=label_str, help="LabelMeaning")  # 由程序传入
    parser.add_argument("--flag", type=int, default=0, help="judeg train or test")  # 由程序传入 训练或测试，默认为训练

    args, unparsed = parser.parse_known_args()

    label_name_list, label_list = deal_label_list(args.LabelName)  # 获取label列表
    data, data_name_list, json_col = deal_feature_list(args.FeaturePath, args.InputName)  # 获取特征文件路径列表

    #  根据数据列数和label确定网络参数
    bp_parameter = {
        'input_size': data.shape[1] - 1,  # 去除label列
        'en_hidden1_size': 64,
        'en_hidden2_size': 128,
        'de_hidden1_size': 64,
        'output_size': len(label_name_list)
     }

    # 训练
    model_new, loss_list, train_data_pred, y_data = train_model(data, bp_parameter, model_name, args.SavePath)

    # 两张训练效果图
    show_train_picture(loss_list, train_data_pred, y_data, args.SavePath, loss_picture_name, pred_picture_name)

    print('save')
    # 生成数据json

    for i in range(len(json_col)):
        temp_json = json.dumps(json_col[i])
        with open(os.path.join(args.SavePath, '{}.json'.format(data_name_list[i])), "w") as f:
            f.write(temp_json)

    xml_dict = {
        'model_par': ['MainBPDiagDll_net.json'],
    }

    # 生成xml
    XmlWrite(xml_dict, args.SavePath)
    print("finished!")

