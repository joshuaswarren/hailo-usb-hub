#include <hailo/hailort.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

using Clock = std::chrono::steady_clock;

static void *alloc_aligned(size_t n) {
    size_t ps = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    size_t al = ((n + ps - 1) / ps) * ps;
    void *p = nullptr;
    if (posix_memalign(&p, ps, al ? al : ps) != 0) return nullptr;
    std::memset(p, 0, al ? al : ps);
    return p;
}

struct Stats {
    std::string model;
    std::string mode;
    int depth = 1;
    int batch_size = 1;
    int count = 0;       // number of requests or batches measured
    int total_items = 0; // count * batch_size
    size_t in_bytes = 0;
    size_t out_bytes = 0;
    size_t async_queue_size = 0;
    double open_ms = 0.0;
    double wall_ms = 0.0;
    double p50_us = 0.0;
    double p95_us = 0.0;
    double p99_us = 0.0;
    double mean_us = 0.0;
    double eff_per_item_p50_us = 0.0;
    double eff_per_item_mean_us = 0.0;
    double fps = 0.0;
    int status = HAILO_SUCCESS;
    std::string error;
};

static void compute_stats(Stats &s, std::vector<double> &us, double wall_ms) {
    s.wall_ms = wall_ms;
    if (us.empty()) return;
    std::sort(us.begin(), us.end());
    auto pct = [&](double p) { return us[static_cast<size_t>(p * (us.size() - 1))]; };
    s.p50_us = pct(0.50);
    s.p95_us = pct(0.95);
    s.p99_us = pct(0.99);
    s.mean_us = std::accumulate(us.begin(), us.end(), 0.0) / us.size();
    s.eff_per_item_p50_us = s.p50_us / s.batch_size;
    s.eff_per_item_mean_us = s.mean_us / s.batch_size;
    s.fps = (wall_ms > 0.0) ? (static_cast<double>(s.total_items) * 1000.0 / wall_ms) : 0.0;
}

static hailort::Expected<std::unique_ptr<hailort::VDevice>> make_vdevice(
    const std::string &dev_id, bool use_default_ids_overload, hailo_scheduling_algorithm_t sched) {
    if (use_default_ids_overload) {
        std::vector<std::string> ids{dev_id};
        return hailort::VDevice::create(ids);
    }
    hailo_vdevice_params_t params = hailort::HailoRTDefaults::get_vdevice_params();
    hailo_device_id_t did{};
    std::strncpy(did.id, dev_id.c_str(), HAILO_MAX_DEVICE_ID_LENGTH - 1);
    params.device_count = 1;
    params.device_ids = &did;
    params.scheduling_algorithm = sched;
    return hailort::VDevice::create(params);
}

struct BufPair {
    void *in_buf = nullptr;
    void *out_buf = nullptr;
    hailort::ConfiguredInferModel::Bindings bindings;
    void free_bufs() {
        bindings = hailort::ConfiguredInferModel::Bindings();
        if (in_buf) { std::free(in_buf); in_buf = nullptr; }
        if (out_buf) { std::free(out_buf); out_buf = nullptr; }
    }
};

static Stats run_sync_mode(const std::string &dev_id, const std::string &hef_path,
                           const std::string &model_name, const std::string &mode_name,
                           bool use_default_overload, hailo_scheduling_algorithm_t sched,
                           bool tune_sched, int iters) {
    Stats s;
    s.model = model_name;
    s.mode = mode_name;
    s.depth = 1;
    s.batch_size = 1;
    s.count = iters;
    s.total_items = iters;

    auto t_open0 = Clock::now();
    auto vdev_exp = make_vdevice(dev_id, use_default_overload, sched);
    if (!vdev_exp) {
        s.status = vdev_exp.status();
        s.error = "VDevice::create failed: " + std::to_string(s.status);
        return s;
    }
    auto vdev = vdev_exp.release();
    auto model_exp = vdev->create_infer_model(hef_path);
    if (!model_exp) {
        s.status = model_exp.status();
        s.error = "create_infer_model failed: " + std::to_string(s.status);
        return s;
    }
    auto model = model_exp.release();
    model->set_batch_size(1);
    auto inp_exp = model->input();
    auto out_exp = model->output();
    if (!inp_exp || !out_exp) {
        s.status = !inp_exp ? inp_exp.status() : out_exp.status();
        s.error = "input/output stream lookup failed";
        return s;
    }
    s.in_bytes = inp_exp->get_frame_size();
    s.out_bytes = out_exp->get_frame_size();

    auto cfg_exp = model->configure();
    if (!cfg_exp) {
        s.status = cfg_exp.status();
        s.error = "configure failed: " + std::to_string(s.status);
        return s;
    }
    auto cfg = cfg_exp.release();
    auto q_exp = cfg.get_async_queue_size();
    if (q_exp) s.async_queue_size = q_exp.value();

    if (tune_sched) {
        auto st1 = cfg.set_scheduler_threshold(1);
        auto st2 = cfg.set_scheduler_timeout(std::chrono::milliseconds(0));
        if (st1 != HAILO_SUCCESS || st2 != HAILO_SUCCESS) {
            s.status = (st1 != HAILO_SUCCESS) ? st1 : st2;
            s.error = "set_scheduler threshold/timeout failed: " + std::to_string(st1) + "/" + std::to_string(st2);
            return s;
        }
    }

    bool activated = false;
    if (!use_default_overload && sched == HAILO_SCHEDULING_ALGORITHM_NONE) {
        auto st = cfg.activate();
        if (st != HAILO_SUCCESS) {
            s.status = st;
            s.error = "activate failed: " + std::to_string(st);
            return s;
        }
        activated = true;
    }

    BufPair bp;
    bp.in_buf = alloc_aligned(s.in_bytes);
    bp.out_buf = alloc_aligned(s.out_bytes);
    auto b_exp = cfg.create_bindings();
    if (!b_exp) {
        s.status = b_exp.status();
        s.error = "create_bindings failed";
        if (activated) cfg.deactivate();
        bp.free_bufs();
        return s;
    }
    bp.bindings = b_exp.release();
    bp.bindings.input()->set_buffer(hailort::MemoryView(bp.in_buf, s.in_bytes));
    bp.bindings.output()->set_buffer(hailort::MemoryView(bp.out_buf, s.out_bytes));
    s.open_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_open0).count();

    for (int i = 0; i < 16; ++i) {
        auto st = cfg.run(bp.bindings, std::chrono::milliseconds(2000));
        if (st != HAILO_SUCCESS) {
            s.status = st;
            s.error = "warmup run failed: " + std::to_string(st);
            if (activated) cfg.deactivate();
            bp.free_bufs();
            return s;
        }
    }

    std::vector<double> us;
    us.reserve(iters);
    auto w0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        auto t0 = Clock::now();
        auto st = cfg.run(bp.bindings, std::chrono::milliseconds(2000));
        auto t1 = Clock::now();
        if (st != HAILO_SUCCESS) {
            s.status = st;
            s.error = "run failed at iter " + std::to_string(i) + ": " + std::to_string(st);
            break;
        }
        us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - w0).count();
    if (s.status == HAILO_SUCCESS) compute_stats(s, us, wall_ms);

    if (activated) cfg.deactivate();
    bp.free_bufs();
    cfg = hailort::ConfiguredInferModel();
    model.reset();
    vdev.reset();
    return s;
}

static Stats run_async_depth_mode(const std::string &dev_id, const std::string &hef_path,
                                  const std::string &model_name, const std::string &mode_name,
                                  int depth, int iters, bool tune_sched = false) {
    Stats s;
    s.model = model_name;
    s.mode = mode_name;
    s.depth = depth;
    s.batch_size = 1;
    s.count = iters;
    s.total_items = iters;

    auto t_open0 = Clock::now();
    auto vdev_exp = make_vdevice(dev_id, true, HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN);
    if (!vdev_exp) {
        s.status = vdev_exp.status();
        s.error = "VDevice::create failed: " + std::to_string(s.status);
        return s;
    }
    auto vdev = vdev_exp.release();
    auto model_exp = vdev->create_infer_model(hef_path);
    if (!model_exp) {
        s.status = model_exp.status();
        s.error = "create_infer_model failed";
        return s;
    }
    auto model = model_exp.release();
    model->set_batch_size(1);
    s.in_bytes = model->input()->get_frame_size();
    s.out_bytes = model->output()->get_frame_size();
    auto cfg_exp = model->configure();
    if (!cfg_exp) {
        s.status = cfg_exp.status();
        s.error = "configure failed";
        return s;
    }
    auto cfg = cfg_exp.release();
    auto q_exp = cfg.get_async_queue_size();
    if (q_exp) s.async_queue_size = q_exp.value();
    if (tune_sched) {
        cfg.set_scheduler_threshold(1);
        cfg.set_scheduler_timeout(std::chrono::milliseconds(0));
    }

    std::vector<BufPair> slots(depth);
    for (int i = 0; i < depth; ++i) {
        slots[i].in_buf = alloc_aligned(s.in_bytes);
        slots[i].out_buf = alloc_aligned(s.out_bytes);
        slots[i].bindings = cfg.create_bindings().release();
        slots[i].bindings.input()->set_buffer(hailort::MemoryView(slots[i].in_buf, s.in_bytes));
        slots[i].bindings.output()->set_buffer(hailort::MemoryView(slots[i].out_buf, s.out_bytes));
    }
    s.open_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_open0).count();

    auto run_phase = [&](int n, std::vector<double> *lat_out, double *wall_ms_out) -> hailo_status {
        std::mutex mu;
        std::condition_variable cv;
        std::vector<int> free_ids;
        free_ids.reserve(depth);
        for (int i = 0; i < depth; ++i) free_ids.push_back(i);
        int completed = 0;
        hailo_status first_err = HAILO_SUCCESS;
        if (lat_out) lat_out->assign(n, 0.0);

        auto w0 = Clock::now();
        for (int i = 0; i < n; ++i) {
            int slot_id = -1;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return !free_ids.empty() || first_err != HAILO_SUCCESS; });
                if (first_err != HAILO_SUCCESS) break;
                slot_id = free_ids.back();
                free_ids.pop_back();
            }
            auto wst = cfg.wait_for_async_ready(std::chrono::milliseconds(5000), 1);
            if (wst != HAILO_SUCCESS) {
                std::lock_guard<std::mutex> lk(mu);
                if (first_err == HAILO_SUCCESS) first_err = wst;
                free_ids.push_back(slot_id);
                break;
            }
            auto t0 = Clock::now();
            auto job_exp = cfg.run_async(slots[slot_id].bindings,
                [&, slot_id, i, t0](const hailort::AsyncInferCompletionInfo &info) {
                    auto t1 = Clock::now();
                    double dt = std::chrono::duration<double, std::micro>(t1 - t0).count();
                    std::lock_guard<std::mutex> lk(mu);
                    if (info.status != HAILO_SUCCESS && first_err == HAILO_SUCCESS) {
                        first_err = info.status;
                    }
                    if (lat_out) (*lat_out)[i] = dt;
                    free_ids.push_back(slot_id);
                    ++completed;
                    cv.notify_all();
                });
            if (!job_exp) {
                std::lock_guard<std::mutex> lk(mu);
                if (first_err == HAILO_SUCCESS) first_err = job_exp.status();
                free_ids.push_back(slot_id);
                break;
            }
            job_exp->detach();
        }
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return static_cast<int>(free_ids.size()) == depth; });
        }
        if (wall_ms_out) *wall_ms_out = std::chrono::duration<double, std::milli>(Clock::now() - w0).count();
        return first_err;
    };

    int warmup = std::max(16, depth * 2);
    auto wst = run_phase(warmup, nullptr, nullptr);
    if (wst != HAILO_SUCCESS) {
        s.status = wst;
        s.error = "warmup async failed: " + std::to_string(wst);
    } else {
        std::vector<double> us;
        double wall_ms = 0.0;
        auto st = run_phase(iters, &us, &wall_ms);
        if (st != HAILO_SUCCESS) {
            s.status = st;
            s.error = "async run failed: " + std::to_string(st);
        } else {
            compute_stats(s, us, wall_ms);
        }
    }

    for (auto &sl : slots) sl.free_bufs();
    cfg = hailort::ConfiguredInferModel();
    model.reset();
    vdev.reset();
    return s;
}

static Stats run_batch_mode(const std::string &dev_id, const std::string &hef_path,
                            const std::string &model_name, const std::string &mode_name,
                            int batch_size, int pipeline_batches, int target_items) {
    Stats s;
    s.model = model_name;
    s.mode = mode_name;
    s.depth = pipeline_batches;
    s.batch_size = batch_size;
    int n_batches = std::max(32, (target_items + batch_size - 1) / batch_size);
    s.count = n_batches;
    s.total_items = n_batches * batch_size;

    auto t_open0 = Clock::now();
    auto vdev_exp = make_vdevice(dev_id, true, HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN);
    if (!vdev_exp) {
        s.status = vdev_exp.status();
        s.error = "VDevice::create failed";
        return s;
    }
    auto vdev = vdev_exp.release();
    auto model_exp = vdev->create_infer_model(hef_path);
    if (!model_exp) {
        s.status = model_exp.status();
        s.error = "create_infer_model failed";
        return s;
    }
    auto model = model_exp.release();
    model->set_batch_size(static_cast<uint16_t>(batch_size));
    s.in_bytes = model->input()->get_frame_size();
    s.out_bytes = model->output()->get_frame_size();

    auto cfg_exp = model->configure();
    if (!cfg_exp) {
        s.status = cfg_exp.status();
        s.error = "configure failed for batch=" + std::to_string(batch_size) + ": " + std::to_string(s.status);
        return s;
    }
    auto cfg = cfg_exp.release();
    auto q_exp = cfg.get_async_queue_size();
    if (q_exp) s.async_queue_size = q_exp.value();

    int eff_pipe = pipeline_batches;
    if (s.async_queue_size > 0 && static_cast<size_t>(batch_size) > s.async_queue_size) {
        s.status = HAILO_INVALID_ARGUMENT;
        s.error = "batch_size exceeds async_queue_size (" + std::to_string(s.async_queue_size) + ")";
        return s;
    }
    if (s.async_queue_size > 0) {
        int max_p = std::max(1, static_cast<int>(s.async_queue_size / batch_size));
        eff_pipe = std::min(eff_pipe, max_p);
    }
    s.depth = eff_pipe;

    struct BatchSlot {
        std::vector<void *> in_bufs;
        std::vector<void *> out_bufs;
        std::vector<hailort::ConfiguredInferModel::Bindings> bindings_vec;
        void free_all() {
            bindings_vec.clear();
            for (void *p : in_bufs) std::free(p);
            for (void *p : out_bufs) std::free(p);
            in_bufs.clear();
            out_bufs.clear();
        }
    };

    std::vector<BatchSlot> slots(eff_pipe);
    for (int p = 0; p < eff_pipe; ++p) {
        slots[p].in_bufs.resize(batch_size);
        slots[p].out_bufs.resize(batch_size);
        slots[p].bindings_vec.reserve(batch_size);
        for (int b = 0; b < batch_size; ++b) {
            slots[p].in_bufs[b] = alloc_aligned(s.in_bytes);
            slots[p].out_bufs[b] = alloc_aligned(s.out_bytes);
            auto bnd = cfg.create_bindings().release();
            bnd.input()->set_buffer(hailort::MemoryView(slots[p].in_bufs[b], s.in_bytes));
            bnd.output()->set_buffer(hailort::MemoryView(slots[p].out_bufs[b], s.out_bytes));
            slots[p].bindings_vec.push_back(std::move(bnd));
        }
    }
    s.open_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_open0).count();

    auto run_phase = [&](int nb, std::vector<double> *lat_out, double *wall_ms_out) -> hailo_status {
        std::mutex mu;
        std::condition_variable cv;
        std::vector<int> free_ids;
        for (int i = 0; i < eff_pipe; ++i) free_ids.push_back(i);
        hailo_status first_err = HAILO_SUCCESS;
        if (lat_out) lat_out->assign(nb, 0.0);

        auto w0 = Clock::now();
        for (int i = 0; i < nb; ++i) {
            int slot_id = -1;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return !free_ids.empty() || first_err != HAILO_SUCCESS; });
                if (first_err != HAILO_SUCCESS) break;
                slot_id = free_ids.back();
                free_ids.pop_back();
            }
            auto wst = cfg.wait_for_async_ready(std::chrono::milliseconds(5000), static_cast<uint32_t>(batch_size));
            if (wst != HAILO_SUCCESS) {
                std::lock_guard<std::mutex> lk(mu);
                if (first_err == HAILO_SUCCESS) first_err = wst;
                free_ids.push_back(slot_id);
                break;
            }
            auto t0 = Clock::now();
            auto job_exp = cfg.run_async(slots[slot_id].bindings_vec,
                [&, slot_id, i, t0](const hailort::AsyncInferCompletionInfo &info) {
                    auto t1 = Clock::now();
                    double dt = std::chrono::duration<double, std::micro>(t1 - t0).count();
                    std::lock_guard<std::mutex> lk(mu);
                    if (info.status != HAILO_SUCCESS && first_err == HAILO_SUCCESS) {
                        first_err = info.status;
                    }
                    if (lat_out) (*lat_out)[i] = dt;
                    free_ids.push_back(slot_id);
                    cv.notify_all();
                });
            if (!job_exp) {
                std::lock_guard<std::mutex> lk(mu);
                if (first_err == HAILO_SUCCESS) first_err = job_exp.status();
                free_ids.push_back(slot_id);
                break;
            }
            job_exp->detach();
        }
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return static_cast<int>(free_ids.size()) == eff_pipe; });
        }
        if (wall_ms_out) *wall_ms_out = std::chrono::duration<double, std::milli>(Clock::now() - w0).count();
        return first_err;
    };

    int warmup_batches = std::max(4, eff_pipe * 2);
    auto wst = run_phase(warmup_batches, nullptr, nullptr);
    if (wst != HAILO_SUCCESS) {
        s.status = wst;
        s.error = "batch warmup failed: " + std::to_string(wst);
    } else {
        std::vector<double> us;
        double wall_ms = 0.0;
        auto st = run_phase(n_batches, &us, &wall_ms);
        if (st != HAILO_SUCCESS) {
            s.status = st;
            s.error = "batch run failed: " + std::to_string(st);
        } else {
            compute_stats(s, us, wall_ms);
        }
    }

    for (auto &sl : slots) sl.free_all();
    cfg = hailort::ConfiguredInferModel();
    model.reset();
    vdev.reset();
    return s;
}

static std::string json_escape(const std::string &s) {
    std::string out;
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else out += c;
    }
    return out;
}

static void print_row(const Stats &s) {
    std::cout << std::left << std::setw(18) << s.model
              << std::setw(26) << s.mode
              << " d=" << std::setw(2) << s.depth
              << " b=" << std::setw(2) << s.batch_size
              << " q=" << std::setw(3) << s.async_queue_size;
    if (s.status != HAILO_SUCCESS) {
        std::cout << " ERR(" << s.status << "): " << s.error << "\n";
        return;
    }
    std::cout << std::fixed << std::setprecision(1)
              << " p50=" << std::setw(7) << s.p50_us << "us"
              << " p95=" << std::setw(7) << s.p95_us << "us"
              << " p99=" << std::setw(7) << s.p99_us << "us"
              << " mean=" << std::setw(7) << s.mean_us << "us"
              << " eff/item=" << std::setw(6) << s.eff_per_item_mean_us << "us"
              << " fps=" << std::setw(7) << s.fps
              << "\n";
}

int main(int argc, char **argv) {
    std::string dev_id = (argc >= 2) ? argv[1] : "usb/002:003";
    std::string out_json = (argc >= 3) ? argv[2] : "usb_transport_bench_results.json";
    int iters = (argc >= 4) ? std::atoi(argv[3]) : 256;
    std::string models_dir = (argc >= 5) ? argv[4] : "models";

    std::vector<std::pair<std::string, std::string>> models = {
        {"mobilenet_v2_1.0", models_dir + "/mobilenet_v2_1.0.hef"},
        {"resnet_v1_50", models_dir + "/resnet_v1_50.hef"}
    };

    std::vector<Stats> all;
    for (const auto &m : models) {
        const auto &name = m.first;
        const auto &hef = m.second;

        auto push = [&](const Stats &st) {
            print_row(st);
            all.push_back(st);
        };

        // Mode 1: Baseline (default VDevice::create(ids) + sync run)
        push(run_sync_mode(dev_id, hef, name, "mode1_baseline_sync", true, HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN, false, iters));

        // Mode 2: No-scheduler (HAILO_SCHEDULING_ALGORITHM_NONE + sync run)
        push(run_sync_mode(dev_id, hef, name, "mode2_no_sched_sync", false, HAILO_SCHEDULING_ALGORITHM_NONE, false, iters));

        // Mode 3: Async pipelined run_async depths 1, 2, 4, 8, 16
        for (int d : {1, 2, 4, 8, 16}) {
            push(run_async_depth_mode(dev_id, hef, name, "mode3_async_d" + std::to_string(d), d, iters, false));
        }

        // Mode 4: Batched inference b=1, 4, 8, 16 via set_batch_size(b) + run_async
        for (int b : {1, 4, 8, 16}) {
            push(run_batch_mode(dev_id, hef, name, "mode4_batch_b" + std::to_string(b) + "_d1", b, 1, iters));
            if (b > 1) {
                push(run_batch_mode(dev_id, hef, name, "mode4_batch_b" + std::to_string(b) + "_pipe", b, 4, iters));
            }
        }

        // Mode 5: Scheduler tuning (default ROUND_ROBIN vs threshold=1 timeout=0ms)
        push(run_sync_mode(dev_id, hef, name, "mode5_rr_default_sync", false, HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN, false, iters));
        push(run_sync_mode(dev_id, hef, name, "mode5_rr_t1_0ms_sync", false, HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN, true, iters));
        push(run_async_depth_mode(dev_id, hef, name, "mode5_rr_t1_0ms_async_d8", 8, iters, true));
    }

    std::ofstream jf(out_json);
    jf << "{\n  \"device\": \"" << json_escape(dev_id) << "\",\n  \"iters\": " << iters << ",\n  \"results\": [\n";
    for (size_t i = 0; i < all.size(); ++i) {
        const auto &s = all[i];
        jf << "    {"
           << "\"model\":\"" << json_escape(s.model) << "\","
           << "\"mode\":\"" << json_escape(s.mode) << "\","
           << "\"depth\":" << s.depth << ","
           << "\"batch_size\":" << s.batch_size << ","
           << "\"count\":" << s.count << ","
           << "\"total_items\":" << s.total_items << ","
           << "\"in_bytes\":" << s.in_bytes << ","
           << "\"out_bytes\":" << s.out_bytes << ","
           << "\"async_queue_size\":" << s.async_queue_size << ","
           << "\"open_ms\":" << std::fixed << std::setprecision(3) << s.open_ms << ","
           << "\"wall_ms\":" << s.wall_ms << ","
           << "\"p50_us\":" << s.p50_us << ","
           << "\"p95_us\":" << s.p95_us << ","
           << "\"p99_us\":" << s.p99_us << ","
           << "\"mean_us\":" << s.mean_us << ","
           << "\"eff_per_item_p50_us\":" << s.eff_per_item_p50_us << ","
           << "\"eff_per_item_mean_us\":" << s.eff_per_item_mean_us << ","
           << "\"fps\":" << s.fps << ","
           << "\"status\":" << s.status << ","
           << "\"error\":\"" << json_escape(s.error) << "\""
           << "}" << (i + 1 < all.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();
    std::cout << "Saved JSON to " << out_json << "\n";
    return 0;
}
