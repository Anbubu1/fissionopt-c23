OPT       ?= -O3 -march=native -DNDEBUG -fno-math-errno -funroll-loops -fno-semantic-interposition -g -fno-omit-frame-pointer
PREFIX    ?= /usr/local
TARGET    := fissionopt
BUILD_DIR := build

WINDOWS_CC      ?= x86_64-w64-mingw32-gcc
WINDOWS_TARGET  ?= $(TARGET).exe
WINDOWS_BUILD   ?= build-windows
WINDOWS_OPT     ?= -O3 -DNDEBUG -fno-math-errno -funroll-loops
WINDOWS_CPPFLAGS ?= -Isrc -isystem $(INI_DIR) -D_WIN32_WINNT=0x0A00
WINDOWS_CFLAGS   ?= -std=c23 -MMD -MP -g $(WINDOWS_OPT)
WINDOWS_LDFLAGS  ?=
WINDOWS_LDLIBS   ?= -lm -lpsapi

OVERHAUL ?= 0
ifeq ($(OVERHAUL),1)
	ALGORITHM := --algorithm overhaul
	BENCHMARKS ?= benchmarks/overhaul
	BENCHMARK_DIR ?= benchmark-results/overhaul
else
	ALGORITHM :=
	BENCHMARKS ?= benchmarks
	BENCHMARK_DIR ?= benchmark-results
endif

SMALL_BM ?= $(BENCHMARKS)/small.ini
MEDIUM_BM ?= $(BENCHMARKS)/medium.ini
LARGE_BM ?= $(BENCHMARKS)/large.ini

BENCHMARK_SEED ?= 54321

DEPS_DIR := deps
INI_DIR  := $(DEPS_DIR)/inih
INI_FILES := $(INI_DIR)/ini.c $(INI_DIR)/ini.h

CPPFLAGS += -Isrc -isystem $(INI_DIR) -D_POSIX_C_SOURCE=200809L
CFLAGS   += -std=c23 -MMD -MP -g $(OPT)
WARN     ?= -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
LDLIBS   += -lm -ldl

APP_SOURCES := main runtime settings evaluation rng tile evaluator overhaul gpu opt net po_config o_config checkpoint ui
OBJECTS     := $(APP_SOURCES:%=$(BUILD_DIR)/%.o) $(BUILD_DIR)/ini.o
TEST_TARGET := $(BUILD_DIR)/test_core
TEST_OBJECTS := $(BUILD_DIR)/settings.o $(BUILD_DIR)/evaluation.o \
	$(BUILD_DIR)/rng.o $(BUILD_DIR)/tile.o $(BUILD_DIR)/evaluator.o \
	$(BUILD_DIR)/overhaul.o $(BUILD_DIR)/gpu.o $(BUILD_DIR)/opt.o \
	$(BUILD_DIR)/net.o $(BUILD_DIR)/test_core.o

.PHONY: all clean deps check-deps check test install windows windows-binary benchmark
all: $(TARGET)

deps: check-deps

$(TARGET): $(OBJECTS)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR):
	mkdir -p $@

$(BUILD_DIR)/%.o: src/%.c | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@

$(BUILD_DIR)/test_core.o: tests/test_core.c | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@

$(TEST_TARGET): $(TEST_OBJECTS)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

test: $(TEST_TARGET)
	./$(TEST_TARGET)

$(BUILD_DIR)/ini.o: $(INI_FILES) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $(INI_DIR)/ini.c -o $@

WINDOWS_OBJECTS := $(APP_SOURCES:%=$(WINDOWS_BUILD)/%.o) $(WINDOWS_BUILD)/ini.o

windows:
	@command -v $(WINDOWS_CC) >/dev/null 2>&1 || { \
		echo "error: $(WINDOWS_CC) not found; install Arch package mingw-w64-gcc" >&2; \
		exit 1; \
	}
	@$(MAKE) --no-print-directory windows-binary

windows-binary: $(WINDOWS_TARGET)

$(WINDOWS_TARGET): $(WINDOWS_OBJECTS)
	$(WINDOWS_CC) $(WINDOWS_LDFLAGS) -static -static-libgcc $^ $(WINDOWS_LDLIBS) -o $@

$(WINDOWS_BUILD):
	mkdir -p $@

$(WINDOWS_BUILD)/%.o: src/%.c | $(WINDOWS_BUILD)
	$(WINDOWS_CC) $(WINDOWS_CPPFLAGS) $(WINDOWS_CFLAGS) $(WARN) -c $< -o $@

$(WINDOWS_BUILD)/ini.o: $(INI_FILES) | $(WINDOWS_BUILD)
	$(WINDOWS_CC) $(WINDOWS_CPPFLAGS) $(WINDOWS_CFLAGS) -c $(INI_DIR)/ini.c -o $@

$(INI_FILES):
	@echo "missing $@; run 'make deps'" >&2; exit 1

check-deps: $(INI_FILES)

check: $(TARGET) $(TEST_TARGET)
	./$(TEST_TARGET)
	./$(TARGET) --help >/dev/null
	./$(TARGET) --ini-template >/dev/null
	./$(TARGET) --ini-template --algorithm overhaul >/dev/null

install: $(TARGET)
	install -Dm755 $(TARGET) $(DESTDIR)$(PREFIX)/bin/$(TARGET)

clean:
	rm -rf $(BUILD_DIR) $(WINDOWS_BUILD) $(TARGET) $(WINDOWS_TARGET)

-include $(OBJECTS:.o=.d)
-include $(WINDOWS_OBJECTS:.o=.d)
-include $(BUILD_DIR)/test_core.d

# Runs each maintained heuristic from a clean initialization with identical settings and seed.
# Each process stops at the first of the 600-second timeout or 1024 MiB RSS cap.
.PHONY: benchmark benchmark-mlp benchmark-sa benchmark-mga benchmark-tabu benchmark-mlp-gpu benchmark-sa-gpu benchmark-mga-gpu benchmark-tabu-gpu benchmark-cpu-sizes benchmark-cpu-small benchmark-cpu-medium benchmark-cpu-large benchmark-gpu-sizes benchmark-gpu-small benchmark-gpu-medium benchmark-gpu-large

benchmark: benchmark-mlp benchmark-sa benchmark-mga benchmark-tabu
	@echo "All CPU benchmarks complete. Results: $(BENCHMARK_DIR)/*.log"

benchmark-gpu: benchmark-mlp-gpu benchmark-sa-gpu benchmark-mga-gpu benchmark-tabu-gpu
	@echo "All GPU benchmarks complete. Results: $(BENCHMARK_DIR)/*.log"

benchmark-mlp: $(TARGET) $(SMALL_BM)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking MLP"
	@./$(TARGET) --ini $(SMALL_BM) $(ALGORITHM) --heuristic mlp --seed $(BENCHMARK_SEED) --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/mlp.state >$(BENCHMARK_DIR)/mlp.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/mlp.log; exit $$status; }

benchmark-sa: $(TARGET) $(SMALL_BM)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking SA"
	@./$(TARGET) --ini $(SMALL_BM) $(ALGORITHM) --heuristic sa --seed $(BENCHMARK_SEED) --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/sa.state >$(BENCHMARK_DIR)/sa.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/sa.log; exit $$status; }

benchmark-mga: $(TARGET) $(SMALL_BM)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking MGA"
	@./$(TARGET) --ini $(SMALL_BM) $(ALGORITHM) --heuristic mga --seed $(BENCHMARK_SEED) --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/mga.state >$(BENCHMARK_DIR)/mga.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/mga.log; exit $$status; }

benchmark-tabu: $(TARGET) $(SMALL_BM)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking Tabu Search"
	@./$(TARGET) --ini $(SMALL_BM) $(ALGORITHM) --heuristic tabu --seed $(BENCHMARK_SEED) --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/tabu.state >$(BENCHMARK_DIR)/tabu.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/tabu.log; exit $$status; }

benchmark-mlp-gpu: $(TARGET) $(SMALL_BM)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking MLP (--gpu)"
	@./$(TARGET) --ini $(SMALL_BM) $(ALGORITHM) --heuristic mlp --gpu --seed $(BENCHMARK_SEED) --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/mlp-gpu.state >$(BENCHMARK_DIR)/mlp-gpu.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/mlp-gpu.log; exit $$status; }

benchmark-sa-gpu: $(TARGET) $(SMALL_BM)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking SA (--gpu)"
	@./$(TARGET) --ini $(SMALL_BM) $(ALGORITHM) --heuristic sa --gpu --seed $(BENCHMARK_SEED) --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/sa-gpu.state >$(BENCHMARK_DIR)/sa-gpu.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/sa-gpu.log; exit $$status; }

benchmark-mga-gpu: $(TARGET) $(SMALL_BM)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking MGA (--gpu)"
	@./$(TARGET) --ini $(SMALL_BM) $(ALGORITHM) --heuristic mga --gpu --seed $(BENCHMARK_SEED) --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/mga-gpu.state >$(BENCHMARK_DIR)/mga-gpu.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/mga-gpu.log; exit $$status; }

benchmark-tabu-gpu: $(TARGET) $(SMALL_BM)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking Tabu Search (--gpu)"
	@./$(TARGET) --ini $(SMALL_BM) $(ALGORITHM) --heuristic tabu --gpu --seed $(BENCHMARK_SEED) --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/tabu-gpu.state >$(BENCHMARK_DIR)/tabu-gpu.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/tabu-gpu.log; exit $$status; }

benchmark-cpu-sizes: benchmark-cpu-small benchmark-cpu-medium benchmark-cpu-large
	@echo "All CPU benchmarks complete. Results: $(BENCHMARK_DIR)/*.log"

benchmark-gpu-sizes: benchmark-gpu-small benchmark-gpu-medium benchmark-gpu-large
	@echo "All GPU benchmarks complete. Results: $(BENCHMARK_DIR)/*.log"

benchmark-cpu-small: $(TARGET) $(SMALL_BM)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking CPU With Tabu Search and Small Benchmark"
	@./$(TARGET) --ini $(SMALL_BM) $(ALGORITHM) --heuristic tabu --seed $(BENCHMARK_SEED) --timeout 60 --oom 1024 --state $(BENCHMARK_DIR)/tabu-cpu-small.state >$(BENCHMARK_DIR)/tabu-cpu-small.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/tabu-cpu-small.log; exit $$status; }

benchmark-cpu-medium: $(TARGET) $(MEDIUM_BM)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking CPU With Tabu Search and Medium Benchmark"
	@./$(TARGET) --ini $(MEDIUM_BM) $(ALGORITHM) --heuristic tabu --seed $(BENCHMARK_SEED) --timeout 60 --oom 1024 --state $(BENCHMARK_DIR)/tabu-cpu-medium.state >$(BENCHMARK_DIR)/tabu-cpu-medium.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/tabu-cpu-medium.log; exit $$status; }

benchmark-cpu-large: $(TARGET) $(LARGE_BM)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking CPU With Tabu Search and Large Benchmark"
	@./$(TARGET) --ini $(LARGE_BM) $(ALGORITHM) --heuristic tabu --seed $(BENCHMARK_SEED) --timeout 60 --oom 1024 --state $(BENCHMARK_DIR)/tabu-cpu-large.state >$(BENCHMARK_DIR)/tabu-cpu-large.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/tabu-cpu-large.log; exit $$status; }

benchmark-gpu-small: $(TARGET) $(SMALL_BM)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking GPU With Tabu Search and Small Benchmark"
	@./$(TARGET) --ini $(SMALL_BM) $(ALGORITHM) --gpu --heuristic tabu --seed $(BENCHMARK_SEED) --timeout 60 --oom 1024 --state $(BENCHMARK_DIR)/tabu-gpu-small.state >$(BENCHMARK_DIR)/tabu-gpu-small.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/tabu-gpu-small.log; exit $$status; }

benchmark-gpu-medium: $(TARGET) $(MEDIUM_BM)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking GPU With Tabu Search and Medium Benchmark"
	@./$(TARGET) --ini $(MEDIUM_BM) $(ALGORITHM) --gpu --heuristic tabu --seed $(BENCHMARK_SEED) --timeout 60 --oom 1024 --state $(BENCHMARK_DIR)/tabu-gpu-medium.state >$(BENCHMARK_DIR)/tabu-gpu-medium.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/tabu-gpu-medium.log; exit $$status; }

benchmark-gpu-large: $(TARGET) $(LARGE_BM)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking GPU With Tabu Search and Large Benchmark"
	@./$(TARGET) --ini $(LARGE_BM) $(ALGORITHM) --gpu --heuristic tabu --seed $(BENCHMARK_SEED) --timeout 60 --oom 1024 --state $(BENCHMARK_DIR)/tabu-gpu-large.state >$(BENCHMARK_DIR)/tabu-gpu-large.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/tabu-gpu-large.log; exit $$status; }
