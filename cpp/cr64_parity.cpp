// cv::dnn parity check for the exported Cr64Net logits graph.
//
// The Python side writes three raw little-endian float32 tensors (input crop,
// reference hm logits, reference off logits) plus the opset-17 ONNX graph. This
// tool feeds the same crop through cv::dnn and fails when either head drifts by
// 1e-3 or more, which is the tolerance the upstream consumer needs for
// "logits are decoded outside the graph" to stay true.
#include <opencv2/dnn.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static std::vector<float> readBin(const std::string &path, size_t n) {
    std::vector<float> v(n);
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "cannot open " << path << "\n";
        std::exit(2);
    }
    f.read(reinterpret_cast<char *>(v.data()), std::streamsize(n * sizeof(float)));
    if (size_t(f.gcount()) != n * sizeof(float)) {
        std::cerr << "short read on " << path << "\n";
        std::exit(2);
    }
    return v;
}

static double maxDiff(const cv::Mat &a, const std::vector<float> &b) {
    CV_Assert(a.isContinuous());
    CV_Assert(size_t(a.total()) == b.size());
    const float *p = a.ptr<float>();
    double m = 0;
    for (size_t i = 0; i < b.size(); ++i)
        m = std::max(m, double(std::abs(p[i] - b[i])));
    return m;
}

int main(int argc, char **argv) {
    std::string onnx, input, hm, off;
    int size = 64;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--onnx" && i + 1 < argc) onnx = argv[++i];
        else if (a == "--input" && i + 1 < argc) input = argv[++i];
        else if (a == "--hm" && i + 1 < argc) hm = argv[++i];
        else if (a == "--off" && i + 1 < argc) off = argv[++i];
        else if (a == "--size" && i + 1 < argc) size = std::stoi(argv[++i]);
    }
    if (onnx.empty() || input.empty() || hm.empty() || off.empty()) {
        std::cerr << "usage: cr64_parity --onnx model.onnx --input input.bin "
                     "--hm hm.bin --off off.bin [--size 64]\n";
        return 2;
    }

    const auto x = readBin(input, size_t(3) * size * size);
    const auto refHm = readBin(hm, size_t(4) * size * size);
    const auto refOff = readBin(off, size_t(8) * size * size);

    int dims[] = {1, 3, size, size};
    cv::Mat blob(4, dims, CV_32F, const_cast<float *>(x.data()));
    cv::dnn::Net net = cv::dnn::readNetFromONNX(onnx);
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    net.setInput(blob);
    std::vector<cv::Mat> outs;
    net.forward(outs, std::vector<cv::String>{"hm", "off"});
    if (outs.size() != 2) {
        std::cerr << "expected 2 outputs, got " << outs.size() << "\n";
        return 3;
    }
    const double dh = maxDiff(outs[0], refHm);
    const double dof = maxDiff(outs[1], refOff);
    std::cout << "parity hm=" << dh << " off=" << dof << "\n";
    return (dh < 1e-3 && dof < 1e-3) ? 0 : 1;
}
