// Offline profile-guided asymmetric expert repacker for DeepSeek-V4.1-Flash (MAYA_DS4_ASYM_DIR).
// Reads <pack>/tensors.txt + GGUF shards, expert profile, and optional FFN activation importance matrix,
// keeps top-H hot experts as Class 0 (original) and repacks the remaining Class 1 experts into
// <out>/L%02d.bin for fast mmap loading by maya-ds4.

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

static size_t align256(size_t n) { return (n + 255u) & ~size_t{255u}; }

static ggml_type parse_type(const std::string& s) {
    std::string u = s;
    for (char& c : u) c = (char) std::toupper((unsigned char) c);
    if (u == "Q2_K") return GGML_TYPE_Q2_K;
    if (u == "Q3_K") return GGML_TYPE_Q3_K;
    if (u == "Q4_K") return GGML_TYPE_Q4_K;
    if (u == "Q5_K") return GGML_TYPE_Q5_K;
    if (u == "Q6_K") return GGML_TYPE_Q6_K;
    if (u == "Q8_0") return GGML_TYPE_Q8_0;
    if (u == "IQ2_XXS") return GGML_TYPE_IQ2_XXS;
    if (u == "IQ2_XS") return GGML_TYPE_IQ2_XS;
    if (u == "IQ3_XXS") return GGML_TYPE_IQ3_XXS;
    if (u == "IQ1_S") return GGML_TYPE_IQ1_S;
    if (u == "IQ4_NL") return GGML_TYPE_IQ4_NL;
    if (u == "IQ3_S") return GGML_TYPE_IQ3_S;
    if (u == "IQ2_S") return GGML_TYPE_IQ2_S;
    if (u == "IQ4_XS") return GGML_TYPE_IQ4_XS;
    if (u == "IQ1_M") return GGML_TYPE_IQ1_M;
    if (u == "MXFP4") return GGML_TYPE_MXFP4;
    return GGML_TYPE_COUNT;
}

static bool pread_all(int fd, void* buf, size_t n, uint64_t off) {
    uint8_t* p = (uint8_t*) buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd, p + done, n - done, (off_t) (off + done));
        if (r <= 0) return false;
        done += (size_t) r;
    }
    return true;
}

static bool write_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*) buf;
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::write(fd, p + done, n - done);
        if (w <= 0) return false;
        done += (size_t) w;
    }
    return true;
}

struct TensorMeta {
    ggml_type type = GGML_TYPE_COUNT;
    int file = -1;
    uint64_t off = 0;
    uint64_t bytes = 0;
    int nrows = 0;
    int ncols = 0;
};

static std::vector<int> parse_layers(const std::string& spec) {
    std::vector<int> out;
    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        auto dash = tok.find('-');
        if (dash != std::string::npos) {
            int a = std::stoi(tok.substr(0, dash));
            int b = std::stoi(tok.substr(dash + 1));
            for (int i = a; i <= b; ++i) out.push_back(i);
        } else {
            out.push_back(std::stoi(tok));
        }
    }
    return out;
}

int main(int argc, char** argv) {
    std::string pack_dir, profile_path, imat_path, out_dir, layers_spec = "5-39";
    std::string gu_str = "iq1_s", dn_str = "q2_k";
    int hot = 32;
    int threads = (int) std::thread::hardware_concurrency();
    bool force = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(1); }
            return argv[++i];
        };
        if (a == "--pack") pack_dir = next();
        else if (a == "--profile") profile_path = next();
        else if (a == "--imat") imat_path = next();
        else if (a == "--out") out_dir = next();
        else if (a == "--layers") layers_spec = next();
        else if (a == "--hot") hot = std::stoi(next());
        else if (a == "--gu") gu_str = next();
        else if (a == "--dn") dn_str = next();
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--force") force = true;
        else { std::fprintf(stderr, "unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (pack_dir.empty() || profile_path.empty() || out_dir.empty()) {
        std::fprintf(stderr, "usage: repack_asym --pack DIR --profile FILE [--imat FILE] --out DIR "
                             "[--layers 5-39] [--hot 32] [--gu iq1_s] [--dn q2_k] [--threads N] [--force]\n");
        return 1;
    }

    const ggml_type gu_t = parse_type(gu_str);
    const ggml_type dn_t = parse_type(dn_str);
    if (gu_t == GGML_TYPE_COUNT || dn_t == GGML_TYPE_COUNT) {
        std::fprintf(stderr, "invalid --gu (%s) or --dn (%s)\n", gu_str.c_str(), dn_str.c_str());
        return 1;
    }
    const std::vector<int> layers = parse_layers(layers_spec);
    if (layers.empty()) { std::fprintf(stderr, "no layers selected\n"); return 1; }

    // Init ggml quantization tables on main thread before spawning workers
    ggml_quantize_init(gu_t);
    if (dn_t != gu_t) ggml_quantize_init(dn_t);

    // Parse tensors.txt
    std::vector<std::string> files;
    std::unordered_map<std::string, TensorMeta> tensors;
    {
        std::ifstream f(pack_dir + "/tensors.txt");
        if (!f) { std::fprintf(stderr, "cannot open %s/tensors.txt\n", pack_dir.c_str()); return 1; }
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            if (line.rfind("file ", 0) == 0) {
                std::istringstream is(line);
                std::string tag; int id; std::string name;
                is >> tag >> id >> name;
                if ((int) files.size() <= id) files.resize((size_t) id + 1);
                std::string p1 = pack_dir + "/" + name;
                std::string p2 = pack_dir + "/../" + name;
                files[(size_t) id] = fs::exists(p1) ? p1 : p2;
            } else if (line.rfind("t layers.", 0) == 0 && line.find(".ffn.experts.") != std::string::npos) {
                std::istringstream is(line);
                std::string tag, name, dtype;
                TensorMeta m;
                is >> tag >> name >> dtype >> m.file >> m.off >> m.bytes >> m.nrows >> m.ncols;
                m.type = parse_type(dtype);
                tensors.emplace(std::move(name), m);
            }
        }
    }
    std::vector<int> fds(files.size(), -1);
    for (size_t i = 0; i < files.size(); ++i) {
        if (files[i].empty()) continue;
        fds[i] = ::open(files[i].c_str(), O_RDONLY);
        if (fds[i] < 0) {
            std::fprintf(stderr, "cannot open shard %zu: %s\n", i, files[i].c_str());
            return 1;
        }
    }

    // Load profile (43 x 384 or 40 x 384 uint32_t)
    const int n_exp = 384;
    std::vector<uint32_t> prof;
    {
        std::ifstream f(profile_path, std::ios::binary | std::ios::ate);
        if (!f) { std::fprintf(stderr, "cannot open profile %s\n", profile_path.c_str()); return 1; }
        size_t sz = (size_t) f.tellg();
        f.seekg(0);
        prof.resize(sz / 4);
        f.read((char*) prof.data(), (std::streamsize) (prof.size() * 4));
    }

    // Load imatrix (optional)
    uint32_t imat_nl = 0, imat_dim = 0;
    std::vector<float> imat_data;
    if (!imat_path.empty()) {
        std::ifstream f(imat_path, std::ios::binary);
        if (!f) { std::fprintf(stderr, "cannot open imat %s\n", imat_path.c_str()); return 1; }
        uint32_t hdr[2] = {};
        f.read((char*) hdr, 8);
        imat_nl = hdr[0];
        imat_dim = hdr[1];
        imat_data.resize((size_t) imat_nl * imat_dim);
        f.read((char*) imat_data.data(), (std::streamsize) (imat_data.size() * 4));
        std::fprintf(stderr, "repack_asym: loaded imat %ux%u from %s\n", imat_nl, imat_dim, imat_path.c_str());
    }

    fs::create_directories(out_dir);
    const char* parts[3] = {"w1", "w3", "w2"};
    const ggml_type dst_types[3] = {gu_t, gu_t, dn_t};
    const int dim = 5120, ff = 2304;
    const std::vector<float> ones_dim((size_t) dim, 1.0f);
    const std::vector<float> ones_ff((size_t) ff, 1.0f);

    const size_t part_bytes[3] = {
        (size_t) ff * ggml_row_size(gu_t, dim),
        (size_t) ff * ggml_row_size(gu_t, dim),
        (size_t) dim * ggml_row_size(dn_t, ff),
    };
    const uint64_t offs[3] = {
        0,
        align256(part_bytes[0]),
        align256(part_bytes[0]) + align256(part_bytes[1]),
    };
    const uint64_t blob_bytes = offs[2] + align256(part_bytes[2]);
    std::fprintf(stderr, "repack_asym: gu=%s dn=%s blob=%.2f MB (w1/w3=%.2f MB, w2=%.2f MB) hot=%d layers=%zu threads=%d\n",
                 ggml_type_name(gu_t), ggml_type_name(dn_t), blob_bytes / 1e6,
                 part_bytes[0] / 1e6, part_bytes[2] / 1e6, hot, layers.size(), threads);

    const auto t_all0 = std::chrono::steady_clock::now();
    for (size_t li = 0; li < layers.size(); ++li) {
        const int il = layers[li];
        char fn[64];
        std::snprintf(fn, sizeof fn, "/L%02d.bin", il);
        const std::string out_path = out_dir + fn;
        if (!force && fs::exists(out_path)) {
            std::fprintf(stderr, "[%zu/%zu] L%02d: already exists, skipping\n", li + 1, layers.size(), il);
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();

        // Rank experts by profile descending (stable_sort matches ds4_model.cu)
        std::vector<int> order((size_t) n_exp);
        std::iota(order.begin(), order.end(), 0);
        const uint32_t* p = prof.data() + (size_t) il * n_exp;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[a] > p[b]; });

        std::vector<int32_t> asym_idx((size_t) n_exp, -1);
        std::vector<int> c1_exps;
        for (int rank = hot; rank < n_exp; ++rank) {
            int e = order[(size_t) rank];
            asym_idx[(size_t) e] = (int32_t) c1_exps.size();
            c1_exps.push_back(e);
        }
        const uint32_t n_c1 = (uint32_t) c1_exps.size();
        const float* imat_row = (!imat_data.empty() && (uint32_t) il < imat_nl && imat_dim == (uint32_t) dim)
                                    ? imat_data.data() + (size_t) il * dim
                                    : ones_dim.data();

        // Resolve source metadata for this layer
        struct Task { int idx; int e; int r; TensorMeta tm; };
        std::vector<Task> tasks;
        tasks.reserve((size_t) n_c1 * 3);
        for (uint32_t ci = 0; ci < n_c1; ++ci) {
            int e = c1_exps[ci];
            for (int r = 0; r < 3; ++r) {
                std::string key = "layers." + std::to_string(il) + ".ffn.experts." + std::to_string(e) + "." + parts[r] + ".weight";
                auto it = tensors.find(key);
                if (it == tensors.end() || it->second.type == GGML_TYPE_COUNT) {
                    std::fprintf(stderr, "missing tensor %s\n", key.c_str());
                    return 1;
                }
                tasks.push_back({(int) ci, e, r, it->second});
            }
        }

        std::vector<uint8_t> payload((size_t) n_c1 * (size_t) blob_bytes, 0);
        std::atomic<size_t> next_task{0};
        std::atomic<bool> failed{false};

        const int nt = std::max(1, std::min(threads, (int) tasks.size()));
        std::vector<std::thread> pool;
        pool.reserve((size_t) nt);
        for (int t = 0; t < nt; ++t) {
            pool.emplace_back([&] {
                std::vector<uint8_t> raw;
                std::vector<float> f32;
                for (;;) {
                    size_t ti = next_task.fetch_add(1);
                    if (ti >= tasks.size() || failed.load(std::memory_order_relaxed)) break;
                    const Task& tk = tasks[ti];
                    raw.resize((size_t) tk.tm.bytes);
                    if (!pread_all(fds[(size_t) tk.tm.file], raw.data(), raw.size(), tk.tm.off)) {
                        failed.store(true);
                        break;
                    }
                    const int64_t ne = (int64_t) tk.tm.nrows * tk.tm.ncols;
                    f32.resize((size_t) ne);
                    const ggml_type_traits* tr = ggml_get_type_traits(tk.tm.type);
                    if (!tr || !tr->to_float) {
                        failed.store(true);
                        break;
                    }
                    tr->to_float(raw.data(), f32.data(), ne);

                    uint8_t* dst = payload.data() + (size_t) tk.idx * (size_t) blob_bytes + offs[tk.r];
                    const float* im = (tk.r < 2) ? imat_row : ones_ff.data();
                    size_t qb = ggml_quantize_chunk(dst_types[tk.r], f32.data(), dst, 0, tk.tm.nrows, tk.tm.ncols, im);
                    if (qb != part_bytes[tk.r]) {
                        std::fprintf(stderr, "size mismatch L%02d e=%d r=%d: got %zu expected %zu\n",
                                     il, tk.e, tk.r, qb, part_bytes[tk.r]);
                        failed.store(true);
                        break;
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
        if (failed.load()) {
            std::fprintf(stderr, "L%02d failed!\n", il);
            return 1;
        }

        // Write 4096-byte header + payloads atomically
        std::vector<uint8_t> hdr(4096, 0);
        const uint64_t magic = 0x314D59534153444Dull;
        const uint32_t il_u = (uint32_t) il, nexp_u = (uint32_t) n_exp;
        const uint32_t gt[3] = {(uint32_t) gu_t, (uint32_t) gu_t, (uint32_t) dn_t};
        std::memcpy(hdr.data() + 0, &magic, 8);
        std::memcpy(hdr.data() + 8, &il_u, 4);
        std::memcpy(hdr.data() + 12, &nexp_u, 4);
        std::memcpy(hdr.data() + 16, gt, 12);
        std::memcpy(hdr.data() + 32, &blob_bytes, 8);
        std::memcpy(hdr.data() + 40, offs, 24);
        std::memcpy(hdr.data() + 64, &n_c1, 4);
        std::memcpy(hdr.data() + 72, asym_idx.data(), (size_t) n_exp * 4);

        const std::string tmp_path = out_path + ".tmp";
        int ofd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (ofd < 0 || !write_all(ofd, hdr.data(), hdr.size()) || !write_all(ofd, payload.data(), payload.size())) {
            std::fprintf(stderr, "write failed for %s\n", tmp_path.c_str());
            if (ofd >= 0) ::close(ofd);
            return 1;
        }
        ::close(ofd);
        fs::rename(tmp_path, out_path);

        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double tot = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all0).count();
        std::fprintf(stderr, "[%zu/%zu] L%02d: %u experts (%.2f GB) in %.1fs (elapsed %.1fs)\n",
                     li + 1, layers.size(), il, n_c1, (4096.0 + payload.size()) / 1e9, dt, tot);
    }

    for (int fd : fds) if (fd >= 0) ::close(fd);
    return 0;
}
