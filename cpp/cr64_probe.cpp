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
//
// Optimisation levers (all optional, all accuracy-neutral by construction):
//   --threads N   cv::setNumThreads before the net is read (0 = leave default);
//   --winograd B  net.enableWinograd(bool) (1 = force on, 0 = force off);
//   --warmup N    N untimed warmup forwards before the timed loop, so a
//                 first-image graph-construction cost does not land in the p50;
//   --profile     print the p50 of the pre-crop / forward / decode phases of
//                 every processed image next to the whole-image p50.
//   --workers W   crop-level parallelism: W concurrent std::threads, each with
//                 its own Net and a batch-1 forward. Measured *slower* than the
//                 single batched forward on every set (OpenCV's built-in pool
//                 does not share its workers between concurrent forward calls),
//                 so it is off by default and kept only to reproduce that
//                 negative result.
// The default set (no flag) reproduces the pre-lever behaviour exactly.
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
#include <stdexcept>
#include <string>
#include <thread>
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
// Kept as a named MatExpr: the in-place `f -= lo; f *= r` form is *not*
// equivalent - `f *= r` binds to the MatExpr(Scalar) overload, whose per-channel
// unroll of Scalar(r, 0, 0, 0) zeroes the two non-blue channels.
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
//
// The sigmoid of every heatmap cell is computed once into a thread-local scratch
// plane and every scan (range, peak, 5x5 mass) reads that plane. The arithmetic
// is unchanged - same formula, same cell, same comparison and summation order -
// so the accepted quads are bit-identical to the direct-logit version; only the
// ~10x redundant exp() calls per cell are gone.
static bool decodeOne(const cv::Mat &hm, const cv::Mat &off, int n, int s,
                      float scoreThr, float massMin, float massMax, Quad &out) {
    static thread_local std::vector<float> sm;
    const size_t plane = size_t(s) * size_t(s);
    sm.resize(4 * plane);
    for (int k = 0; k < 4; ++k) {
        float *sk = sm.data() + size_t(k) * plane;
        for (int r = 0; r < s; ++r) {
            const float *hk = hm.ptr<float>(n, k, r);
            for (int c = 0; c < s; ++c) sk[r * s + c] = sig(hk[c]);
        }
    }
    for (int k = 0; k < 4; ++k) {
        const float *sk = sm.data() + size_t(k) * plane;
        float mn = 2.0f, mx = -1.0f;
        for (int r = 0; r < s; ++r) {
            for (int c = 0; c < s; ++c) {
                float v = sk[r * s + c];
                mn = std::min(mn, v);
                mx = std::max(mx, v);
            }
        }
        if (mx - mn <= FLAT_EPS) return false;
        float best = -1;
        int br = -1, bc = -1;
        for (int r = 0; r < s; ++r) {
            for (int c = 0; c < s; ++c) {
                float v = sk[r * s + c];
                if (v < scoreThr) continue;
                bool isMax = true;
                for (int dr = -PEAK_RADIUS; dr <= PEAK_RADIUS && isMax; ++dr)
                    for (int dc = -PEAK_RADIUS; dc <= PEAK_RADIUS && isMax; ++dc) {
                        int rr = r + dr, cc = c + dc;
                        if (rr < 0 || cc < 0 || rr >= s || cc >= s) continue;
                        if (sk[rr * s + cc] > v) isMax = false;
                    }
                if (!isMax) continue;
                float mass = 0;
                for (int dr = -PEAK_RADIUS; dr <= PEAK_RADIUS; ++dr)
                    for (int dc = -PEAK_RADIUS; dc <= PEAK_RADIUS; ++dc) {
                        int rr = r + dr, cc = c + dc;
                        if (rr < 0 || cc < 0 || rr >= s || cc >= s) continue;
                        mass += sk[rr * s + cc];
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

// Forward exactly one crop through `net` and decode it. Used by the worker path,
// where the batch axis stays at 1 so the graph engine reuses one shape plan and
// the parallelism comes from concurrent crops instead of from inside one conv.
static bool runOne(cv::dnn::Net &net, const cv::Mat &crop, std::vector<cv::Mat> &outs,
                   float scoreThr, float massMin, float massMax, Quad &q,
                   double *decMs = nullptr) {
    cv::Mat blob;
    cv::dnn::blobFromImages(std::vector<cv::Mat>{crop}, blob, 1.0,
                            cv::Size(crop.cols, crop.rows), cv::Scalar(), false,
                            false, CV_32F);
    net.setInput(blob);
    outs.clear();
    net.forward(outs, std::vector<cv::String>{"hm", "off"});
    if (outs.size() != 2) throw std::runtime_error("expected 2 outputs");
    if (outs[0].size[0] != 1 || outs[0].size[2] != crop.rows ||
        outs[0].size[3] != crop.cols || outs[1].size[0] != 1)
        throw std::runtime_error("worker forward returned an unexpected shape");
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = decodeOne(outs[0], outs[1], 0, crop.rows, scoreThr, massMin,
                              massMax, q);
    if (decMs)
        *decMs += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t0).count();
    return ok;
}

int main(int argc, char **argv) {
    std::string inPath, outPath, onnx, timePath;
    int crop = 64;
    int threads = 0, winograd = -1, warmup = 0, workers = 0;
    bool profile = false;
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
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--winograd" && i + 1 < argc) winograd = std::stoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = std::stoi(argv[++i]);
        else if (a == "--workers" && i + 1 < argc) workers = std::stoi(argv[++i]);
        else if (a == "--profile") profile = true;
        else if (a == "--score-thr" && i + 1 < argc) scoreThr = std::stof(argv[++i]);
        else if (a == "--mass-min" && i + 1 < argc) massMin = std::stof(argv[++i]);
        else if (a == "--mass-max" && i + 1 < argc) massMax = std::stof(argv[++i]);
    }
    if (inPath.empty() || outPath.empty() || onnx.empty()) {
        std::cerr << "usage: cr64_probe --in dets.tsv --out corners.tsv "
                     "--onnx model.onnx [--time times.tsv] [--crop 64] "
                     "[--expand 0.2] [--score-thr 0.2] [--mass-min 1] "
                     "[--mass-max 80] [--threads 0] [--winograd -1] "
                     "[--warmup 0] [--workers 0] [--profile]\n";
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

    if (threads > 0) cv::setNumThreads(threads);
    cv::dnn::Net net = cv::dnn::readNetFromONNX(onnx);
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    if (winograd >= 0) net.enableWinograd(winograd != 0);
    // Worker path: one independent Net per worker (Net::forward is not
    // thread-safe and a copy shares the impl), each fed batch-1 crops.
    std::vector<cv::dnn::Net> workerNets(workers > 0 ? workers : 0);
    for (auto &wn : workerNets) {
        wn = cv::dnn::readNetFromONNX(onnx);
        wn.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        wn.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        if (winograd >= 0) wn.enableWinograd(winograd != 0);
    }

    // Optional untimed warmup: N forwards on a synthetic crop-sized batch, so
    // graph allocation / weight packing does not land in the first timed image.
    for (int w = 0; w < warmup; ++w) {
        cv::Mat z(crop, crop, CV_32FC3, cv::Scalar::all(0));
        std::vector<cv::Mat> warm(1, z);
        cv::Mat blob;
        cv::dnn::blobFromImages(warm, blob, 1.0, cv::Size(crop, crop),
                                cv::Scalar(), false, false, CV_32F);
        net.setInput(blob);
        std::vector<cv::Mat> outs;
        net.forward(outs, std::vector<cv::String>{"hm", "off"});
        for (auto &wn : workerNets) {
            wn.setInput(blob);
            wn.forward(outs, std::vector<cv::String>{"hm", "off"});
        }
    }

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
    std::vector<double> times, preTimes, fwdTimes, decTimes;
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
        cv::Mat resized;  // reused across the crops of one image
        for (const auto &box : g.boxes) {
            cv::Rect rc = cropRect(box, expand, img.cols, img.rows);
            if (rc.width < 4 || rc.height < 4) continue;
            cv::Mat c;
            cv::resize(img(rc), resized, cv::Size(crop, crop));
            resized.convertTo(c, CV_32F);
            normalizeMinMax(c);
            crops.push_back(c);
            rects.push_back(rc);
        }
        const auto t1 = std::chrono::steady_clock::now();
        std::vector<std::pair<size_t, Quad>> found;
        if (!crops.empty() && !workerNets.empty() && crops.size() > 1) {
            // Crop-level parallelism: `nW` independent Nets each stride over the
            // crop list, so the accepted set is identical to the batched path
            // whatever the schedule (results land in per-crop slots).
            const int nW = int(std::min(workerNets.size(), crops.size()));
            std::vector<Quad> quads(crops.size());
            std::vector<char> ok(crops.size(), 0);
            std::vector<std::string> errs(static_cast<size_t>(nW), std::string());
            std::vector<double> decMs(size_t(nW), 0.0);
            std::vector<std::thread> th;
            th.reserve(size_t(nW));
            for (int w = 0; w < nW; ++w)
                th.emplace_back([&, w]() {
                    try {
                        std::vector<cv::Mat> outs;
                        for (size_t k = size_t(w); k < crops.size(); k += size_t(nW)) {
                            Quad q;
                            if (runOne(workerNets[size_t(w)], crops[k], outs,
                                       scoreThr, massMin, massMax, q,
                                       &decMs[size_t(w)])) {
                                quads[k] = q;
                                ok[k] = 1;
                            }
                        }
                    } catch (const std::exception &e) {
                        errs[size_t(w)] = e.what();
                    }
                });
            for (auto &t : th) t.join();
            for (const auto &e : errs)
                if (!e.empty()) {
                    std::cerr << "worker forward failed: " << e << "\n";
                    return 4;
                }
            const auto t2 = std::chrono::steady_clock::now();
            fwdTimes.push_back(std::chrono::duration<double, std::milli>(
                                   t2 - t1).count());
            // Every worker decodes inside its own wall; the slowest worker's
            // decode time is the per-image decode exposure of this path.
            decTimes.push_back(*std::max_element(decMs.begin(), decMs.end()));
            for (size_t k = 0; k < crops.size(); ++k)
                if (ok[k]) found.emplace_back(k, quads[k]);
        } else if (!crops.empty()) {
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
            const auto t2 = std::chrono::steady_clock::now();
            for (size_t k = 0; k < crops.size(); ++k) {
                Quad q;
                if (decodeOne(outs[0], outs[1], int(k), crop, scoreThr,
                              massMin, massMax, q))
                    found.emplace_back(k, q);
            }
            const auto t3 = std::chrono::steady_clock::now();
            fwdTimes.push_back(std::chrono::duration<double, std::milli>(
                                   t2 - t1).count());
            decTimes.push_back(std::chrono::duration<double, std::milli>(
                                   t3 - t2).count());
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
                // Pixel-center convention (E14). The measured fact is a
                // constant half pixel between this stage's quads and the
                // decoder: shifting by -0.5f raised FA hit .862 -> .944 with no
                // rotation or scale. Which stage owns it is not measured - the
                // crop resize inverse (the pixel block rc.x..rc.x+rc.width-1
                // has a border grid at rc.x - 0.5) and the decoder's 0..63 grid
                // of pixel centers explain it equally and were not separated.
                // Same shift as cr64.infer.map_quad.
                float x = rc.x + f.second[c].x * rc.width - 0.5f;
                float y = rc.y + f.second[c].y * rc.height - 0.5f;
                out << '\t' << x << ' ' << y;
            }
            out << '\n';
            ++kept;
        }
        times.push_back(ms);
        preTimes.push_back(std::chrono::duration<double, std::milli>(
                               t1 - t0).count());
        if (timeOut) timeOut << g.image << '\t' << ms << '\n';
    }
    auto p50Of = [](std::vector<double> v) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const double p50 = p50Of(times);
    std::cout << "imgs=" << times.size() << " corner_p50=" << p50 << "ms rows="
              << kept << " threads=" << cv::getNumThreads()
              << " winograd=" << (winograd < 0 ? -1 : winograd)
              << " warmup=" << warmup << " workers=" << workers;
    if (profile)
        std::cout << " pre_p50=" << p50Of(preTimes)
                  << "ms fwd_p50=" << p50Of(fwdTimes)
                  << "ms dec_p50=" << p50Of(decTimes) << "ms";
    std::cout << "\n";
    return 0;
}
