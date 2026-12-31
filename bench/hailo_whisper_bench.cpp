#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>
#include "hailo/vdevice.hpp"
#include "hailo/genai/speech2text/speech2text.hpp"

using namespace hailort;
using namespace hailort::genai;
using SteadyClock = std::chrono::steady_clock;

int main(int argc, char **argv) {
    std::string hef_path = argv[1];
    std::string pcm_path = (argc >= 3) ? argv[2] : "";
    std::vector<float> audio;
    if (!pcm_path.empty()) {
        std::ifstream f(pcm_path, std::ios::binary | std::ios::ate);
        size_t sz = f.tellg();
        f.seekg(0);
        audio.resize(sz / sizeof(float));
        f.read(reinterpret_cast<char*>(audio.data()), sz);
    } else {
        audio.resize(16000 * 10, 0.0f);
    }
    double audio_sec = static_cast<double>(audio.size()) / 16000.0;

    auto t0 = SteadyClock::now();
    auto vdev = VDevice::create_shared().release();
    auto s2t = Speech2Text::create(vdev, Speech2TextParams(hef_path)).release();
    double load_s = std::chrono::duration<double>(SteadyClock::now() - t0).count();

    auto params = s2t.create_generator_params().release();
    params.set_language("en");
    params.set_task(Speech2TextTask::TRANSCRIBE);

    std::cout << "model=" << hef_path << " load_s=" << load_s << " audio_sec=" << audio_sec << "\n";
    for (int run = 0; run < 3; ++run) {
        auto ts = SteadyClock::now();
        auto res = s2t.generate_all_text(
            MemoryView(audio.data(), audio.size() * sizeof(float)), params);
        double ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - ts).count();
        if (!res) {
            std::cerr << "run=" << (run + 1) << " failed status=" << res.status() << "\n";
            return 2;
        }
        double rtf = (ms / 1000.0) / audio_sec;
        std::cout << "run=" << (run + 1) << " ms=" << ms << " rtf=" << rtf
                  << " speed_x=" << (1.0 / rtf) << " text=\"" << res.value() << "\"\n";
    }
    return 0;
}
