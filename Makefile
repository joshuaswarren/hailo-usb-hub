.PHONY: all hub bench clean

all: hub bench

hub:
	$(MAKE) -C hub

bench:
	g++ -O2 -std=c++17 -Wall -Wextra -o bench/usb_transport_bench bench/usb_transport_bench.cpp -lhailort -pthread
	g++ -O2 -std=c++17 -Wall -Wextra -o bench/hailo_infer_rtt bench/hailo_infer_rtt.cpp -lhailort -pthread
	g++ -O2 -std=c++17 -Wall -Wextra -o bench/hailo_whisper_bench bench/hailo_whisper_bench.cpp -lhailort -pthread
	g++ -O2 -std=c++17 -Wall -Wextra -o bench/test_multimodel bench/test_multimodel.cpp -lhailort -pthread

clean:
	$(MAKE) -C hub clean
	rm -f bench/usb_transport_bench bench/hailo_infer_rtt bench/hailo_whisper_bench bench/test_multimodel
