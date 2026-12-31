#include <hailo/hailort.hpp>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <unistd.h>
#include <vector>

static void *alloc_aligned(size_t n) {
    size_t ps = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    size_t al = ((n + ps - 1) / ps) * ps;
    void *p = nullptr;
    if (posix_memalign(&p, ps, al ? al : ps) != 0) return nullptr;
    std::memset(p, 0, al ? al : ps);
    return p;
}

int main(int argc, char **argv) {
    if (argc < 3) { std::cerr << "Usage: " << argv[0] << " <dev> <hef> [iters=256]\n"; return 1; }
    std::string dev_id = argv[1], hef = argv[2];
    int iters = (argc >= 4) ? std::atoi(argv[3]) : 256;

    auto t_open0 = std::chrono::steady_clock::now();
    std::vector<std::string> ids{dev_id};
    auto vdev = hailort::VDevice::create(ids).release();
    auto model = vdev->create_infer_model(hef).release();
    model->set_batch_size(1);
    auto inp = model->input().release();
    auto out = model->output().release();
    size_t in_b = inp.get_frame_size(), out_b = out.get_frame_size();
    auto cfg = model->configure().release();
    void *in_buf = alloc_aligned(in_b), *out_buf = alloc_aligned(out_b);
    auto bindings = cfg.create_bindings().release();
    bindings.input()->set_buffer(hailort::MemoryView(in_buf, in_b));
    bindings.output()->set_buffer(hailort::MemoryView(out_buf, out_b));
    double open_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_open0).count();

    for (int i = 0; i < 16; ++i) {
        auto st = cfg.run(bindings, std::chrono::milliseconds(50));
        if (st != HAILO_SUCCESS) { std::cerr << "warmup fail " << st << "\n"; return 2; }
    }
    std::vector<double> us;
    us.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        auto st = cfg.run(bindings, std::chrono::milliseconds(50));
        auto t1 = std::chrono::steady_clock::now();
        if (st != HAILO_SUCCESS) { std::cerr << "run fail " << st << "\n"; return 3; }
        us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(us.begin(), us.end());
    double mean = std::accumulate(us.begin(), us.end(), 0.0) / us.size();
    auto pct = [&](double p) { return us[static_cast<size_t>(p * (us.size() - 1))]; };
    std::cout << hef << " open_ms=" << open_ms
              << " in_B=" << in_b << " out_B=" << out_b
              << " p50_us=" << pct(0.50) << " p95_us=" << pct(0.95)
              << " p99_us=" << pct(0.99) << " mean_us=" << mean
              << " hz=" << (1e6 / mean) << "\n";
    bindings = hailort::ConfiguredInferModel::Bindings();
    cfg = hailort::ConfiguredInferModel();
    model.reset();
    vdev.reset();
    std::free(in_buf);
    std::free(out_buf);
    return 0;
}
