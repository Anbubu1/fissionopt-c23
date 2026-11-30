OPT       ?= -O3 -march=native -DNDEBUG -fno-math-errno -flto -funroll-loops -fno-semantic-interposition -g -fno-omit-frame-pointer
PREFIX    ?= /usr/local
TARGET    := fissionopt
BUILD_DIR := build
BENCHMARK_DIR ?= benchmark-results
BENCHMARK_INI ?= benchmark.ini
BENCHMARK_SEED ?= 54321

DEPS_DIR := deps
INI_DIR  := $(DEPS_DIR)/inih
INI_FILES := $(INI_DIR)/ini.c $(INI_DIR)/ini.h

CPPFLAGS += -Isrc -isystem $(INI_DIR) -D_POSIX_C_SOURCE=200809L
CFLAGS   += -std=c23 -MMD -MP -g $(OPT)
WARN     := -Wall -Wextra -Wpedantic -Wconversion -Wshadow
LDLIBS   += -lm -ldl

APP_SOURCES := main fission gpu opt net config checkpoint
OBJECTS     := $(APP_SOURCES:%=$(BUILD_DIR)/%.o) $(BUILD_DIR)/ini.o

.PHONY: all clean deps check-deps install benchmark
all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR):
	mkdir -p $@

$(BUILD_DIR)/%.o: src/%.c | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@

$(BUILD_DIR)/ini.o: $(INI_FILES) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $(INI_DIR)/ini.c -o $@

$(INI_FILES):
	@echo "missing $@; run 'make deps'" >&2; exit 1

check-deps: $(INI_FILES)

install: $(TARGET)
	install -Dm755 $(TARGET) $(DESTDIR)$(PREFIX)/bin/$(TARGET)

clean:
	rm -rf $(BUILD_DIR) $(TARGET)

-include $(OBJECTS:.o=.d)

# Runs each maintained heuristic from a clean initialization with identical settings and seed.
# Each process stops at the first of the 600-second timeout or 1024 MiB RSS cap.
.PHONY: benchmark benchmark-mlp benchmark-sa benchmark-mga benchmark-tabu benchmark-mlp-gpu benchmark-sa-gpu benchmark-mga-gpu benchmark-tabu-gpu

benchmark: benchmark-mlp benchmark-sa benchmark-mga benchmark-tabu \
	benchmark-mlp-gpu benchmark-sa-gpu benchmark-mga-gpu benchmark-tabu-gpu
	@echo "All benchmarks complete. Results: $(BENCHMARK_DIR)/*.log"

benchmark-mlp: $(TARGET) $(BENCHMARK_INI)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking MLP"
	@./$(TARGET) --ini $(BENCHMARK_INI) --heuristic mlp --seed $(BENCHMARK_SEED) --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/mlp.state >$(BENCHMARK_DIR)/mlp.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/mlp.log; exit $$status; }

benchmark-sa: $(TARGET) $(BENCHMARK_INI)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking SA"
	@./$(TARGET) --ini $(BENCHMARK_INI) --heuristic sa --seed $(BENCHMARK_SEED) --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/sa.state >$(BENCHMARK_DIR)/sa.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/sa.log; exit $$status; }

benchmark-mga: $(TARGET) $(BENCHMARK_INI)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking MGA"
	@./$(TARGET) --ini $(BENCHMARK_INI) --heuristic mga --seed $(BENCHMARK_SEED) --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/mga.state >$(BENCHMARK_DIR)/mga.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/mga.log; exit $$status; }

benchmark-tabu: $(TARGET) $(BENCHMARK_INI)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking Tabu Search"
	@./$(TARGET) --ini $(BENCHMARK_INI) --heuristic tabu --seed $(BENCHMARK_SEED) --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/tabu.state >$(BENCHMARK_DIR)/tabu.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/tabu.log; exit $$status; }

benchmark-mlp-gpu: $(TARGET) $(BENCHMARK_INI)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking MLP (--gpu)"
	@./$(TARGET) --ini $(BENCHMARK_INI) --heuristic mlp --gpu --seed $(BENCHMARK_SEED) --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/mlp-gpu.state >$(BENCHMARK_DIR)/mlp-gpu.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/mlp-gpu.log; exit $$status; }

benchmark-sa-gpu: $(TARGET) $(BENCHMARK_INI)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking SA (--gpu)"
	@./$(TARGET) --ini $(BENCHMARK_INI) --heuristic sa --gpu --seed $(BENCHMARK_SEED) --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/sa-gpu.state >$(BENCHMARK_DIR)/sa-gpu.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/sa-gpu.log; exit $$status; }

benchmark-mga-gpu: $(TARGET) $(BENCHMARK_INI)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking MGA (--gpu)"
	@./$(TARGET) --ini $(BENCHMARK_INI) --heuristic mga --gpu --seed $(BENCHMARK_SEED) --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/mga-gpu.state >$(BENCHMARK_DIR)/mga-gpu.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/mga-gpu.log; exit $$status; }

benchmark-tabu-gpu: $(TARGET) $(BENCHMARK_INI)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking Tabu Search (--gpu)"
	@./$(TARGET) --ini $(BENCHMARK_INI) --heuristic tabu --gpu --seed $(BENCHMARK_SEED) --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/tabu-gpu.state >$(BENCHMARK_DIR)/tabu-gpu.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/tabu-gpu.log; exit $$status; }
