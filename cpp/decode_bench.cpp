// C++ hybrid decoder: rectified quad -> md64_dict size head -> adaptive bits
// -> 17-dictionary 4-rotation codebook match. Input TSV comes from corners JSON.
// `--quad-scales` decodes each quad at several scales about its centroid and
// `--consensus best|vote` folds the candidates back into one id; the defaults
// (1.0 / best) are the single-scale decode.
#include <opencv2/calib3d.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>
#include <opencv2/objdetect/aruco_dictionary.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using Quad = std::array<cv::Point2f, 4>;

static const std::vector<std::string> NAMES = {
    "DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_4X4_1000",
    "DICT_5X5_50", "DICT_5X5_100", "DICT_5X5_250", "DICT_5X5_1000",
    "DICT_6X6_50", "DICT_6X6_100", "DICT_6X6_250", "DICT_6X6_1000",
    "DICT_7X7_50", "DICT_7X7_100", "DICT_7X7_250", "DICT_7X7_1000",
    "DICT_ARUCO_MIP_36H12"};
static const std::vector<int> SIZES = {4, 5, 6, 7};

static cv::aruco::PredefinedDictionaryType dictType(int i) {
    static const cv::aruco::PredefinedDictionaryType t[] = {
        cv::aruco::DICT_4X4_50, cv::aruco::DICT_4X4_100,
        cv::aruco::DICT_4X4_250, cv::aruco::DICT_4X4_1000,
        cv::aruco::DICT_5X5_50, cv::aruco::DICT_5X5_100,
        cv::aruco::DICT_5X5_250, cv::aruco::DICT_5X5_1000,
        cv::aruco::DICT_6X6_50, cv::aruco::DICT_6X6_100,
        cv::aruco::DICT_6X6_250, cv::aruco::DICT_6X6_1000,
        cv::aruco::DICT_7X7_50, cv::aruco::DICT_7X7_100,
        cv::aruco::DICT_7X7_250, cv::aruco::DICT_7X7_1000,
        cv::aruco::DICT_ARUCO_MIP_36h12};
    return t[i];
}

struct Code {
    int id = -1;
    int dict = -1;
    std::vector<unsigned char> bits;
};

struct Group {
    std::string image;
    double detMs = 0, cornerMs = 0;
    std::vector<Quad> quads;
};

static Quad orderQuad(const Quad &in) {
    Quad q = in;
    cv::Point2f c(0, 0);
    for (auto &p : q) c += p;
    c *= 0.25f;
    std::array<int, 4> idx = {0, 1, 2, 3};
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return std::atan2(q[a].y - c.y, q[a].x - c.x) <
               std::atan2(q[b].y - c.y, q[b].x - c.x);
    });
    Quad out;
    for (int k = 0; k < 4; ++k) out[k] = q[idx[k]];
    double area = 0;
    for (int i = 0; i < 4; ++i) {
        auto a = out[i], b = out[(i + 1) % 4];
        area += (double)a.x * b.y - (double)b.x * a.y;
    }
    if (area < 0) std::reverse(out.begin(), out.end());
    return out;
}

static std::vector<unsigned char> rotate90(const std::vector<unsigned char> &a, int s) {
    std::vector<unsigned char> o(a.size());
    for (int r = 0; r < s; ++r)
        for (int c = 0; c < s; ++c)
            o[c * s + (s - 1 - r)] = a[r * s + c];
    return o;
}

static std::vector<Code> buildCodes(int size,
                                    const std::vector<cv::aruco::Dictionary> &dicts) {
    std::vector<Code> out;
    for (size_t di = 0; di < dicts.size(); ++di) {
        const auto &d = dicts[di];
        if (d.markerSize != size) continue;
        int side = (size + 2) * 8;
        for (int id = 0; id < d.bytesList.rows; ++id) {
            cv::Mat img;
            d.generateImageMarker(id, side, img, 1);
            std::vector<unsigned char> bits(size * size);
            double cell = side / double(size + 2);
            for (int r = 0; r < size; ++r)
                for (int c = 0; c < size; ++c)
                    bits[r * size + c] =
                        img.at<uchar>(int((r + 1.5) * cell),
                                      int((c + 1.5) * cell)) > 127;
            auto b = bits;
            for (int k = 0; k < 4; ++k) {
                Code code;
                code.id = id; code.dict = int(di); code.bits = b;
                out.push_back(std::move(code));
                b = rotate90(b, size);
            }
        }
    }
    return out;
}

static int hamming(const std::vector<unsigned char> &a,
                   const std::vector<unsigned char> &b) {
    int d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += a[i] != b[i];
    return d;
}

static std::vector<unsigned char> sampleBits(const cv::Mat &g32, int s) {
    cv::Mat bw;
    cv::adaptiveThreshold(g32, bw, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C,
                          cv::THRESH_BINARY, 31, 5);
    std::vector<unsigned char> bits(s * s);
    double cell = 32.0 / (s + 2);
    for (int r = 0; r < s; ++r)
        for (int c = 0; c < s; ++c) {
            int y = int((r + 1.5) * cell), x = int((c + 1.5) * cell);
            bits[r * s + c] = bw.at<uchar>(y, x) > 127;
        }
    return bits;
}

struct Decode {
    bool ok = false;
    int id = -1, dict = -1, size = 0;
    float score = 1e9f;
};

// `topk` is how many of the four size-head logits are searched. 4 makes the
// search exhaustive, so a size the head ranks last is still reachable; 3 is the
// historical setting and leaves the fourth size untested.
static Decode decode(const cv::Mat &gray, const Quad &quadIn,
                     cv::dnn::Net &net,
                     const std::map<int, std::vector<Code>> &codes,
                     int topk, float hthr) {
    Decode ret;
    Quad q = orderQuad(quadIn);
    std::vector<cv::Point2f> src(q.begin(), q.end());
    std::vector<cv::Point2f> dst = {{0, 0}, {63, 0}, {63, 63}, {0, 63}};
    cv::Mat H = cv::getPerspectiveTransform(src, dst);
    cv::Mat g64;
    cv::warpPerspective(gray, g64, H, cv::Size(64, 64), cv::INTER_LINEAR,
                        cv::BORDER_REPLICATE);
    cv::Mat g32;
    cv::resize(g64, g32, cv::Size(32, 32), 0, 0, cv::INTER_LINEAR);
    cv::Mat blob = cv::dnn::blobFromImage(g64, 1.0 / 255.0, cv::Size(64, 64),
                                          cv::Scalar(), false, false, CV_32F);
    net.setInput(blob);
    cv::Mat sizeOut = net.forward("size");
    std::vector<int> idx = {0, 1, 2, 3};
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return sizeOut.at<float>(0, a) > sizeOut.at<float>(0, b);
    });
    float best = 1e9f;
    for (int k = 0; k < topk && k < int(SIZES.size()); ++k) {
        int s = SIZES[idx[k]];
        auto bits = sampleBits(g32, s);
        for (const auto &c : codes.at(s)) {
            int d = hamming(bits, c.bits);
            float score = d / float(s * s);
            if (score < best) {
                best = score;
                ret.id = c.id; ret.dict = c.dict; ret.size = s;
            }
        }
    }
    ret.score = best;
    ret.ok = best <= hthr;
    return ret;
}

// `--quad-scales` CSV: positive finite factors applied to each input quad about
// its centroid before decoding, so a decode that is sensitive to a sub-pixel
// quad shift is sampled at several nearby quads instead of one. 1.0 is the
// identity and is special-cased to feed decode() the untouched quad, which is
// what keeps the default single-scale run bit-for-bit equal to the pre-scale
// decoder (re-deriving a quad as c + (p - c) * 1.0f is not float-identical).
static bool parseScales(const std::string &csv, std::vector<float> &out) {
    out.clear();
    size_t a = 0;
    while (true) {
        size_t b = csv.find(',', a);
        if (b == std::string::npos) b = csv.size();
        std::string tok = csv.substr(a, b - a);
        size_t lo = tok.find_first_not_of(" \t");
        size_t hi = tok.find_last_not_of(" \t");
        if (lo == std::string::npos) {
            std::cerr << "decode_bench: --quad-scales has an empty entry in '"
                      << csv << "'\n";
            return false;
        }
        tok = tok.substr(lo, hi - lo + 1);
        char *end = nullptr;
        float v = std::strtof(tok.c_str(), &end);
        if (end == tok.c_str() || *end != '\0') {
            std::cerr << "decode_bench: --quad-scales entry '" << tok
                      << "' is not a number\n";
            return false;
        }
        if (!std::isfinite(v) || v <= 0.0f) {
            std::cerr << "decode_bench: --quad-scales entry '" << tok
                      << "' must be a positive finite factor\n";
            return false;
        }
        out.push_back(v);
        if (b == csv.size()) break;
        a = b + 1;
    }
    return true;
}

static Quad scaleQuad(const Quad &q, float s) {
    cv::Point2f c(0, 0);
    for (const auto &p : q) c += p;
    c *= 0.25f;
    Quad o;
    for (int k = 0; k < 4; ++k) {
        o[k].x = c.x + (q[k].x - c.x) * s;
        o[k].y = c.y + (q[k].y - c.y) * s;
    }
    return o;
}

// `best`: the lowest-score ok candidate, first one wins ties - the single-scale
// rule applied across scales. `vote`: the id with the most ok votes, ties broken
// by the lowest score of that id, then by the lower id (map iteration order), so
// the result never depends on the scale order.
static Decode consensusBest(const std::vector<Decode> &cands) {
    Decode out;
    for (const auto &d : cands)
        if (d.ok && (!out.ok || d.score < out.score)) out = d;
    return out;
}

static Decode consensusVote(const std::vector<Decode> &cands) {
    std::map<int, int> votes;
    for (const auto &d : cands)
        if (d.ok) ++votes[d.id];
    int bestId = -1, bestVotes = 0;
    float bestScore = 1e9f;
    for (const auto &kv : votes) {
        float sc = 1e9f;
        for (const auto &d : cands)
            if (d.ok && d.id == kv.first && d.score < sc) sc = d.score;
        if (kv.second > bestVotes ||
            (kv.second == bestVotes && sc < bestScore)) {
            bestId = kv.first; bestVotes = kv.second; bestScore = sc;
        }
    }
    Decode out;
    if (bestId < 0) return out;
    for (const auto &d : cands)
        if (d.ok && d.id == bestId && (!out.ok || d.score < out.score)) out = d;
    return out;
}

static std::vector<std::string> splitTab(const std::string &line) {
    std::vector<std::string> out;
    size_t a = 0;
    while (a <= line.size()) {
        size_t b = line.find('\t', a);
        if (b == std::string::npos) b = line.size();
        out.push_back(line.substr(a, b - a));
        a = b + 1;
    }
    return out;
}

int main(int argc, char **argv) {
    std::string inPath, predPath, timePath;
    std::string onnx = "work_dirs/multidict_decoder/md64_dict.onnx";
    std::string scaleCsv = "1.0";
    std::string consensus = "best";
    float hthr = 0.15f;
    int limit = 0;
    int topk = 3;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--in") inPath = argv[++i];
        else if (a == "--pred") predPath = argv[++i];
        else if (a == "--time") timePath = argv[++i];
        else if (a == "--onnx") onnx = argv[++i];
        else if (a == "--hthr") hthr = std::stof(argv[++i]);
        else if (a == "--topk") topk = std::stoi(argv[++i]);
        else if (a == "--limit") limit = std::stoi(argv[++i]);
        else if (a == "--quad-scales") scaleCsv = argv[++i];
        else if (a == "--consensus") consensus = argv[++i];
    }
    if (inPath.empty() || predPath.empty()) {
        std::cerr << "usage: decode_bench --in corners.tsv --pred preds.tsv "
                     "[--time timing.tsv] [--onnx model.onnx] [--hthr 0.15] "
                     "[--topk 3] [--quad-scales 1.0] "
                     "[--consensus best|vote] [--limit N]\n";
        return 2;
    }
    if (topk < 1 || topk > int(SIZES.size())) {
        std::cerr << "decode_bench: --topk must be 1.." << SIZES.size()
                  << ", got " << topk << "\n";
        return 2;
    }
    std::vector<float> scales;
    if (!parseScales(scaleCsv, scales)) return 2;
    if (consensus != "best" && consensus != "vote") {
        std::cerr << "decode_bench: --consensus must be 'best' or 'vote', got '"
                  << consensus << "'\n";
        return 2;
    }

    std::vector<cv::aruco::Dictionary> dicts;
    for (size_t i = 0; i < NAMES.size(); ++i)
        dicts.push_back(cv::aruco::getPredefinedDictionary(dictType(int(i))));
    std::map<int, std::vector<Code>> codes;
    for (int s : SIZES) codes[s] = buildCodes(s, dicts);
    for (int s : SIZES) std::cerr << "codes[" << s << "]=" << codes[s].size() << "\n";
    std::cerr << "topk=" << topk << "\n";
    std::cerr << "quad_scales=" << scaleCsv << " consensus=" << consensus
              << "\n";

    cv::dnn::Net net = cv::dnn::readNetFromONNX(onnx);
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    std::ifstream in(inPath);
    if (!in) { std::cerr << "cannot open " << inPath << "\n"; return 2; }
    std::vector<Group> groups;
    std::map<std::string, int> gidx;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto p = splitTab(line);
        if (p.size() < 7) continue;
        auto it = gidx.find(p[0]);
        if (it == gidx.end()) {
            int k = int(groups.size());
            gidx[p[0]] = k;
            groups.push_back({p[0], std::stod(p[1]), std::stod(p[2]), {}});
            it = gidx.find(p[0]);
        }
        Group &g = groups[it->second];
        Quad q;
        for (int k = 0; k < 4; ++k) {
            std::stringstream pk(p[3 + k]);
            pk >> q[k].x >> q[k].y;
        }
        g.quads.push_back(q);
        if (limit && int(groups.size()) >= limit) break;
    }

    std::ofstream pred(predPath), timing;
    if (!timePath.empty()) timing.open(timePath);
    std::vector<double> dms;
    for (const auto &g : groups) {
        cv::Mat img = cv::imread(g.image, cv::IMREAD_GRAYSCALE);
        if (img.empty()) continue;
        auto t0 = std::chrono::steady_clock::now();
        for (const auto &q : g.quads) {
            std::vector<Decode> cands;
            cands.reserve(scales.size());
            for (float s : scales) {
                if (s == 1.0f) cands.push_back(decode(img, q, net, codes, topk, hthr));
                else cands.push_back(decode(img, scaleQuad(q, s), net, codes,
                                            topk, hthr));
            }
            Decode d = consensus == "vote" ? consensusVote(cands)
                                           : consensusBest(cands);
            if (!d.ok) continue;
            pred << g.image << '\t' << d.id << '\t' << d.size << '\t'
                 << d.score;
            for (auto &pt : q) pred << '\t' << pt.x << ' ' << pt.y;
            pred << '\n';
        }
        double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        dms.push_back(ms);
        if (timing.is_open()) timing << g.image << '\t' << ms << '\n';
    }
    std::sort(dms.begin(), dms.end());
    double p50 = dms.empty() ? 0 : dms[dms.size() / 2];
    std::cout << "decoded_imgs=" << groups.size() << " decode_p50=" << p50
              << "ms\n";
    return 0;
}
