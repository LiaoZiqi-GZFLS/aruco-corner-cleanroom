// Batched cv::dnn corner probe: dets.tsv + ONNX -> corners.tsv.
//
// One image at a time: every detection box is cropped with the training crop
// window (expand of each side, clamped to the image), resized to the network
// input, min-max normalized over the whole crop, and the whole per-image box
// set is pushed through one cv::dnn forward. The graph emits raw logits, so the
// decode is the C++ port of cr64.decode.decode_heatmaps: per-corner-channel
// local peak above the score floor, window mass gate, mass*peak ranking, then
// the convexity / sliver / area quad gate. A crop without four accepted corners
// is dropped, so each output row is a decodable marker.
//
// corner_ms is per image and covers crop, resize, normalize, forward and decode
// for every box of that image; imread is outside the timer on purpose. It is
// emitted on every corners row of that image and, with --time, also on a
// one-line-per-image timing TSV, so an image whose boxes all fail the gate still
// contributes its cost to the latency distribution.
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using Quad = std::array<cv::Point2f, 4>;

// A channel whose sigmoid'd values span less than this has no peak at all; the
// same floor cr64.decode uses to reject a saturated (e.g. untrained) heatmap
// before the mass scan.
static const float FLAT_EPS = 1e-6f;
static const int PEAK_RADIUS = 2;

struct Group {
    std::string image;
    double detMs = 0;
    std::vector<cv::Rect2f> boxes;
};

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

// Expand (x1,y1,x2,y2) by `expand` of each side, round with the half-pixel nudge
// cr64.data.crop_window uses, and clamp the far edge to w-1/h-1 inclusive.
static cv::Rect cropRect(const cv::Rect2f &b, double expand, int w, int h) {
    double dx = expand * b.width, dy = expand * b.height;
    int x1 = int(std::max(double(b.x) - (dx + 0.5), 0.0));
    int y1 = int(std::max(double(b.y) - (dy + 0.5), 0.0));
    int x2 = int(std::min(double(b.x + b.width) + dx + 0.5, double(w - 1)));
    int y2 = int(std::min(double(b.y + b.height) + dy + 0.5, double(h - 1)));
    return cv::Rect(cv::Point(x1, y1), cv::Point(x2, y2));
}

// cr64.data.normalize_crop("minmax"): one range over the whole 3-channel crop and
// a denominator floored (not nudged) at 1e-6, so a constant crop maps to zeros.
static void normalizeMinMax(cv::Mat &f) {
    double lo = 0, hi = 0;
    cv::minMaxLoc(f.reshape(1, 1), &lo, &hi);
    f = (f - lo) * (1.0 / std::max(hi - lo, 1e-6));
}

static float sig(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// cr64.decode.quad_ok: convex with one cross-product sign, no sliver, and an
// area that is neither collapsed nor the whole crop.
static bool geomOk(const Quad &q) {
    for (const auto &p : q)
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) return false;
    float cross[4];
    for (int i = 0; i < 4; ++i) {
        cv::Point2f a = q[(i + 1) % 4] - q[i];
        cv::Point2f b = q[(i + 2) % 4] - q[(i + 1) % 4];
        cross[i] = a.x * b.y - a.y * b.x;
    }
    bool pos = cross[0] > 0 && cross[1] > 0 && cross[2] > 0 && cross[3] > 0;
    bool neg = cross[0] < 0 && cross[1] < 0 && cross[2] < 0 && cross[3] < 0;
    if (!pos && !neg) return false;
    float mn = 1e9f, mx = 0;
    for (int i = 0; i < 4; ++i) {
        float d = cv::norm(q[(i + 1) % 4] - q[i]);
        mn = std::min(mn, d);
        mx = std::max(mx, d);
    }
    if (mn < 1e-3f || mx / mn > 4.0f) return false;
    float area = 0;
    for (int i = 0; i < 4; ++i)
        area += q[i].x * q[(i + 1) % 4].y - q[(i + 1) % 4].x * q[i].y;
    area = std::abs(area) * 0.5f;
    return area >= 0.05f && area <= 0.98f;
}

// Gated decode of one crop from pre-sigmoid logits: exactly one peak per corner
// channel, ranked by peak*mass, or the crop is rejected.
static bool decodeOne(const cv::Mat &hm, const cv::Mat &off, int n, int s,
                      float scoreThr, float massMin, float massMax, Quad &out) {
    for (int k = 0; k < 4; ++k) {
        float mn = 2.0f, mx = -1.0f;
        for (int r = 0; r < s; ++r) {
            const float *hk = hm.ptr<float>(n, k, r);
            for (int c = 0; c < s; ++c) {
                float v = sig(hk[c]);
                mn = std::min(mn, v);
                mx = std::max(mx, v);
            }
        }
        if (mx - mn <= FLAT_EPS) return false;
        float best = -1;
        int br = -1, bc = -1;
        for (int r = 0; r < s; ++r) {
            const float *hk = hm.ptr<float>(n, k, r);
            for (int c = 0; c < s; ++c) {
                float v = sig(hk[c]);
                if (v < scoreThr) continue;
                bool isMax = true;
                for (int dr = -PEAK_RADIUS; dr <= PEAK_RADIUS && isMax; ++dr)
                    for (int dc = -PEAK_RADIUS; dc <= PEAK_RADIUS && isMax; ++dc) {
                        int rr = r + dr, cc = c + dc;
                        if (rr < 0 || cc < 0 || rr >= s || cc >= s) continue;
                        if (sig(hm.ptr<float>(n, k, rr)[cc]) > v) isMax = false;
                    }
                if (!isMax) continue;
                float mass = 0;
                for (int dr = -PEAK_RADIUS; dr <= PEAK_RADIUS; ++dr)
                    for (int dc = -PEAK_RADIUS; dc <= PEAK_RADIUS; ++dc) {
                        int rr = r + dr, cc = c + dc;
                        if (rr < 0 || cc < 0 || rr >= s || cc >= s) continue;
                        mass += sig(hm.ptr<float>(n, k, rr)[cc]);
                    }
                if (mass < massMin || mass > massMax) continue;
                float score = v * mass;
                if (score > best) { best = score; br = r; bc = c; }
            }
        }
        if (br < 0) return false;
        float ox = sig(off.ptr<float>(n, 2 * k, br)[bc]);
        float oy = sig(off.ptr<float>(n, 2 * k + 1, br)[bc]);
        out[k] = cv::Point2f((bc + ox) / s, (br + oy) / s);
    }
    return geomOk(out);
}

int main(int argc, char **argv) {
    std::string inPath, outPath, onnx, timePath;
    int crop = 64;
    double expand = 0.2;
    float scoreThr = 0.2f, massMin = 1.0f, massMax = 80.0f;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--in" && i + 1 < argc) inPath = argv[++i];
        else if (a == "--out" && i + 1 < argc) outPath = argv[++i];
        else if (a == "--onnx" && i + 1 < argc) onnx = argv[++i];
        else if (a == "--time" && i + 1 < argc) timePath = argv[++i];
        else if (a == "--crop" && i + 1 < argc) crop = std::stoi(argv[++i]);
        else if (a == "--expand" && i + 1 < argc) expand = std::stod(argv[++i]);
        else if (a == "--score-thr" && i + 1 < argc) scoreThr = std::stof(argv[++i]);
        else if (a == "--mass-min" && i + 1 < argc) massMin = std::stof(argv[++i]);
        else if (a == "--mass-max" && i + 1 < argc) massMax = std::stof(argv[++i]);
    }
    if (inPath.empty() || outPath.empty() || onnx.empty()) {
        std::cerr << "usage: cr64_probe --in dets.tsv --out corners.tsv "
                     "--onnx model.onnx [--time times.tsv] [--crop 64] "
                     "[--expand 0.2] [--score-thr 0.2] [--mass-min 1] "
                     "[--mass-max 80]\n";
        return 2;
    }

    // Group by image in first-appearance order so one imread and one forward
    // serve every box of that image, whatever the row order of the input.
    std::ifstream in(inPath);
    if (!in) {
        std::cerr << "cannot open " << inPath << "\n";
        return 2;
    }
    std::vector<Group> groups;
    std::map<std::string, size_t> gidx;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto p = splitTab(line);
        if (p.size() < 3) continue;
        std::stringstream ss(p[2]);
        cv::Rect2f box;
        ss >> box.x >> box.y >> box.width >> box.height;
        if (!ss) continue;
        box.width -= box.x;
        box.height -= box.y;
        auto it = gidx.find(p[0]);
        if (it == gidx.end()) {
            it = gidx.emplace(p[0], groups.size()).first;
            groups.push_back({p[0], std::stod(p[1]), {}});
        }
        groups[it->second].boxes.push_back(box);
    }

    cv::dnn::Net net = cv::dnn::readNetFromONNX(onnx);
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    std::ofstream out(outPath);
    if (!out) {
        std::cerr << "cannot write " << outPath << "\n";
        return 2;
    }
    // Optional per-image timing TSV: one `image \t corner_ms` line for every
    // image that was read and processed, accepted boxes or not.
    std::ofstream timeOut;
    if (!timePath.empty()) {
        timeOut.open(timePath);
        if (!timeOut) {
            std::cerr << "cannot write " << timePath << "\n";
            return 2;
        }
    }
    std::vector<double> times;
    size_t kept = 0;
    for (const auto &g : groups) {
        cv::Mat img = cv::imread(g.image, cv::IMREAD_COLOR);
        if (img.empty()) {
            std::cerr << "skip unreadable image " << g.image << "\n";
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<cv::Mat> crops;
        std::vector<cv::Rect> rects;
        for (const auto &box : g.boxes) {
            cv::Rect rc = cropRect(box, expand, img.cols, img.rows);
            if (rc.width < 4 || rc.height < 4) continue;
            cv::Mat c;
            cv::resize(img(rc), c, cv::Size(crop, crop));
            c.convertTo(c, CV_32F);
            normalizeMinMax(c);
            crops.push_back(c);
            rects.push_back(rc);
        }
        std::vector<std::pair<size_t, Quad>> found;
        if (!crops.empty()) {
            cv::Mat blob;
            cv::dnn::blobFromImages(crops, blob, 1.0, cv::Size(crop, crop),
                                    cv::Scalar(), false, false, CV_32F);
            net.setInput(blob);
            std::vector<cv::Mat> outs;
            net.forward(outs, std::vector<cv::String>{"hm", "off"});
            if (outs.size() != 2) {
                std::cerr << "expected 2 outputs, got " << outs.size() << "\n";
                return 3;
            }
            // Both heads must come back on the requested grid for the whole
            // batch; anything else means the graph and --crop disagree.
            if (outs[0].size[0] != int(crops.size()) || outs[0].size[2] != crop ||
                outs[0].size[3] != crop || outs[1].size[0] != int(crops.size()) ||
                outs[1].size[2] != crop || outs[1].size[3] != crop) {
                std::cerr << "batched forward returned " << outs[0].size << " / "
                          << outs[1].size << " for " << crops.size()
                          << " crops at " << crop << "px\n";
                return 4;
            }
            for (size_t k = 0; k < crops.size(); ++k) {
                Quad q;
                if (decodeOne(outs[0], outs[1], int(k), crop, scoreThr,
                              massMin, massMax, q))
                    found.emplace_back(k, q);
            }
        }
        // One measurement per processed image, taken after forward and decode,
        // so it is recorded even when nothing survived the gates (including a
        // zero-crop image, whose cost is just the crop loop).
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        for (const auto &f : found) {
            const cv::Rect &rc = rects[f.first];
            out << g.image << '\t' << g.detMs << '\t' << ms;
            for (int c = 0; c < 4; ++c) {
                float x = rc.x + f.second[c].x * rc.width;
                float y = rc.y + f.second[c].y * rc.height;
                out << '\t' << x << ' ' << y;
            }
            out << '\n';
            ++kept;
        }
        times.push_back(ms);
        if (timeOut) timeOut << g.image << '\t' << ms << '\n';
    }
    std::sort(times.begin(), times.end());
    double p50 = times.empty() ? 0 : times[times.size() / 2];
    std::cout << "imgs=" << times.size() << " corner_p50=" << p50 << "ms rows="
              << kept << "\n";
    return 0;
}
