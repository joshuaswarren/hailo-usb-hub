#include "hailo/hailort.hpp"
#include "hailo/hailort_defaults.hpp"
#include "hailo/genai/speech2text/speech2text.hpp"
#include <iostream>
#include <vector>
#include <thread>
#include <chrono>
#include <fstream>

using namespace hailort;

int main(int argc, char** argv) {
    std::string models_dir = (argc >= 2) ? argv[1] : "models";
    std::string audio_path = (argc >= 3) ? argv[2] : "speech_16k.f32";
    auto params = HailoRTDefaults::get_vdevice_params();
    params.scheduling_algorithm = HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN;
    auto vdevice_exp = VDevice::create_shared(params);
    if (!vdevice_exp) {
        std::cerr << "VDevice failed: " << vdevice_exp.status() << "\n";
        return 1;
    }
    auto vdevice = vdevice_exp.release();
    std::cout << "Created shared VDevice (ROUND_ROBIN)\n";

    auto m1 = vdevice->create_infer_model(models_dir + "/mobilenet_v2_1.0.hef").expect("m1");
    auto c1 = m1->configure().expect("c1");
    std::cout << "Configured mobilenet_v2_1.0.hef\n";

    auto m2 = vdevice->create_infer_model(models_dir + "/resnet_v1_50.hef").expect("m2");
    auto c2 = m2->configure().expect("c2");
    std::cout << "Configured resnet_v1_50.hef\n";

    auto m3 = vdevice->create_infer_model(models_dir + "/yolov8s.hef").expect("m3");
    auto c3 = m3->configure().expect("c3");
    std::cout << "Configured yolov8s.hef\n";

    genai::Speech2TextParams s2t_params;
    s2t_params.set_model(models_dir + "/Whisper-Base.hef");
    auto s2t_exp = genai::Speech2Text::create(vdevice, s2t_params);
    if (!s2t_exp) {
        std::cerr << "Whisper-Base on same VDevice FAILED: " << s2t_exp.status() << "\n";
    } else {
        std::cout << "Configured Whisper-Base.hef on SAME VDevice!\n";
    }

    auto run_infer = [](const char* name, std::shared_ptr<InferModel> im, ConfiguredInferModel& cim, int iters) {
        auto bindings = cim.create_bindings().expect("bindings");
        std::vector<std::vector<uint8_t>> bufs;
        for (const auto& inp : im->inputs()) {
            bufs.emplace_back(inp.get_frame_size(), 127);
            bindings.input(inp.name())->set_buffer(MemoryView(bufs.back().data(), bufs.back().size()));
        }
        for (const auto& out : im->outputs()) {
            bufs.emplace_back(out.get_frame_size(), 0);
            bindings.output(out.name())->set_buffer(MemoryView(bufs.back().data(), bufs.back().size()));
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            auto st = cim.run(bindings, std::chrono::milliseconds(10000));
            if (HAILO_SUCCESS != st) {
                std::cerr << name << " run failed at " << i << ": " << st << "\n";
                return;
            }
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::cout << name << ": " << iters << " runs in " << ms << " ms (" << (ms/iters) << " ms/run)\n";
    };

    std::thread t1(run_infer, "mobilenet_v2", m1, std::ref(c1), 50);
    std::thread t2(run_infer, "resnet_v1_50", m2, std::ref(c2), 50);
    std::thread t3(run_infer, "yolov8s", m3, std::ref(c3), 20);
    std::thread t4([&]() {
        if (!s2t_exp) return;
        std::ifstream f(audio_path, std::ios::binary);
        std::vector<uint8_t> audio((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        auto t0 = std::chrono::steady_clock::now();
        auto res = s2t_exp.value().generate_all_text(MemoryView(audio.data(), audio.size()));
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!res) {
            std::cerr << "Whisper concurrent run FAILED: " << res.status() << "\n";
        } else {
            std::cout << "Whisper-Base concurrent: " << ms << " ms -> " << res.value().substr(0, 80) << "\n";
        }
    });
    t1.join(); t2.join(); t3.join(); t4.join();
    return 0;
}
