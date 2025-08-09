#include <iostream>
#include <vector>
#include <cmath>
#include <random>

using namespace std;

vector<double> ceemdan(vector<double> signal, int max_imf, int noise_seed) {
    // 初始化IMF列表
    vector<vector<double>> imfs;

    // 对信号进行EMD分解，得到第一个IMF
    vector<double> imf = emd(signal);
    imfs.push_back(imf);

    // 迭代分解剩余信号
    vector<double> residual = signal - imfs.back();
    for (int i = 1; i < max_imf; i++) {
        // 生成自适应噪声
        default_random_engine generator(noise_seed + i);
        normal_distribution<double> distribution(0, std::sqrt(residual.size()));
        vector<double> noise(residual.size());
        for (int j = 0; j < residual.size(); j++) {
            noise[j] = distribution(generator);
        }
        // 添加自适应噪声到剩余信号中
        vector<double> signal_with_noise = residual + noise;
        // 对添加噪声后的信号进行EMD分解
        vector<double> imf = emd(signal_with_noise);
        // 将分解得到的IMF加入到IMF列表中
        imfs.push_back(imf);
        // 更新剩余信号
        residual = residual - imf;
    }

    // 将IMF列表转换为一维向量并返回
    vector<double> result;
    for (auto imf : imfs) {
        for (auto value : imf) {
            result.push_back(value);
        }
    }
    return result;
}

vector<double> emd(vector<double> signal) {
    // 初始化剩余信号和IMF分量
    vector<double> residual = signal;
    vector<double> imf;

    while (true) {
        // 找出信号的所有极值点
        vector<int> maxima;
        vector<int> minima;
        for (int i = 1; i < signal.size() - 1; i++) {
            if (signal[i - 1] < signal[i] && signal[i] > signal[i + 1]) {
                maxima.push_back(i);
            } else if (signal[i - 1] > signal[i] && signal[i] < signal[i + 1]) {
                minima.push_back(i);
            }
        }
        // 如果极值点数量不足3个，跳出循环
        if (maxima.size() + minima.size() < 3) {
            break;
        }
        // 使用三次样条插值法拟合上包络线和下包络线，并计算均值线
        vector<double> x(signal.size());
        for (int i = 0; i < signal.size(); i++) {
            x[i] = i;
        }
        vector<double> y_max(maxima.size());
        for (int i = 0; i < maxima.size(); i++) {
            y_max[i] = signal[maxima[i]];
        }
        vector<double> y_min(minima.size());
        for (int i = 0; i < minima.size(); i++) {
            y_min[i] = signal[minima[i]];
        }
        // 使用线性插值计算均值线，这里简化了插值方法以方便实现
        double a = (y_max[0] + y_min[0]) / 2;
        double b = (y_max[maxima.size() - 1] + y_min[minima.size() - 1]) / 2;
        double c = (y_max[0] - y_min[0]) / (maxima[0] - minima[0]);
        vector<double> mean_envelope(signal.size());
        for (int i = 0; i < signal.size(); i++) {
            mean_envelope[i] = a + b * i + c * i * i;
        }
        // 更新剩余信号和IMF分量
        residual = residual - mean_envelope;
        for (auto value


####################################

#include <iostream>
#include <vector>
#include <cstdlib>
#include <ctime>
#include <valarray>

using namespace std;

// 定义EMD函数
vector<double> emd(vector<double> signal) {
    vector<double> imf;
    vector<double> residual = signal;
    while (residual.size() > 1) {
        // 生成自适应噪声
        srand(time(NULL));
        vector<double> noise(residual.size());
        for (int i = 0; i < residual.size(); i++) {
            noise[i] = (rand() % 21 - 10) / 100.0;
        }
        // 添加自适应噪声到剩余信号中
        vector<double> x_with_noise = residual + noise;
        // 对添加噪声后的信号进行EMD分解
        vector<double> imf_temp = emd(x_with_noise);
        // 将分解得到的IMF加入到IMF列表中
        imf.push_back(imf_temp);
        // 更新剩余信号
        residual = residual - imf_temp;
    }
    return imf;
}

// CEEMDAN算法实现
vector<double> ceeMdan(vector<double> signal, int max_imf, double epsilon, double noise_seed) {
    // 初始化IMF列表和剩余信号列表
    vector<vector<double>> imfs(max_imf);  // IMF列表，每个元素指向一个IMF向量数组的首元素
    vector<vector<double>> residuals(max_imf);  // 剩余信号列表，每个元素指向一个剩余信号向量数组的首元素
    for (int i = 0; i < max_imf; i++) {
        imfs[i].resize(signal.size());  // 分配内存空间，初始化为0
        residuals[i].resize(signal.size());  // 分配内存空间，初始化为0
    }
    vector<double>& imf = residuals[0];  // 当前IMF向量数组的首元素，初始化为剩余信号向量数组的首元素
    // 迭代分解剩余信号，直到只剩下一个剩余信号（即只剩下一个IMF分量）或达到最大迭代次数
    int iter = 0;  // 当前迭代次数，初始化为0
    while (imf.size() > 1 && iter < max_imf) {
        // 生成自适应噪声并添加到剩余信号中
        srand(noise_seed + iter);
        vector<double> noise(signal.size());
        for (int i = 0; i < signal.size(); i++) {
            noise[i] = (rand() % 21 - 10) / 100.0;
        }
        vector<double> x_with_noise = residuals.back() + noise;
        // 对添加噪声后的信号进行EMD分解，得到下一个IMF分量
        vector<double> imf_temp = emd(x_with_noise);
        // 将分解得到的IMF加入到IMF列表中，并更新剩余信号列表和当前IMF向量数组的首元素
        imfs.push_back(imf_temp);
        residuals.push_back(residuals.back() - imf_temp);
        imf = residuals.back();
        iter++;  // 更新迭代次数
    }
    return imfs;  // 返回IMF列表
}

int main() {
    const int n = 100;  // 信号长度为100，可以根据需要修改为其他值
    srand(time(NULL));  // 设置随机种子为当前时间，保证每次运行结果不同
    vector<double> signal(n);  // 创建信号向量数组，初始化为随机数
    for (int i = 0; i < n; i++) {
        signal[i] = (rand() % 21 - 10) / 100.0;  // 将随机数转化为-1/10 <= x <= 1/10之间的实数，保证信号范围合适且分布均匀
    }
    const int max_imf

