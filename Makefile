OPT       ?= -O3 -march=native -DNDEBUG -fno-math-errno -flto -ffast-math -funroll-loops -fno-semantic-interposition
PREFIX    ?= /usr/local
TARGET    := fissionopt
BUILD_DIR := build
BENCHMARK_DIR ?= benchmark-results
BENCHMARK_INI ?= benchmark.ini

DEPS_DIR := deps
INI_DIR  := $(DEPS_DIR)/inih
INI_FILES := $(INI_DIR)/ini.c $(INI_DIR)/ini.h

CPPFLAGS += -Isrc -isystem $(INI_DIR) -D_POSIX_C_SOURCE=200809L
CFLAGS   += -std=c23 -MMD -MP -g $(OPT)
WARN     := -Wall -Wextra -Wpedantic -Wconversion -Wshadow
LDLIBS   += -lm

APP_SOURCES := main fission opt net config checkpoint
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

# Runs each heuristic from a clean initialization with identical settings and limits.
# Each process stops at the first of the 600-second timeout or 1024 MiB RSS cap.
benchmark: $(TARGET) $(BENCHMARK_INI)
	@mkdir -p $(BENCHMARK_DIR)
	@echo "Benchmarking MLP (logs: $(BENCHMARK_DIR)/mlp.log)"
	@./$(TARGET) --ini $(BENCHMARK_INI) --heuristic mlp --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/mlp.state >$(BENCHMARK_DIR)/mlp.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/mlp.log; exit $$status; }
	@echo "Benchmarking SA (logs: $(BENCHMARK_DIR)/sa.log)"
	@./$(TARGET) --ini $(BENCHMARK_INI) --heuristic sa --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/sa.state >$(BENCHMARK_DIR)/sa.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/sa.log; exit $$status; }
	@echo "Benchmarking VNS (logs: $(BENCHMARK_DIR)/vns.log)"
	@./$(TARGET) --ini $(BENCHMARK_INI) --heuristic vns --timeout 600 --oom 1024 --state $(BENCHMARK_DIR)/vns.state >$(BENCHMARK_DIR)/vns.log 2>&1 || { status=$$?; cat $(BENCHMARK_DIR)/vns.log; exit $$status; }
	@echo "Benchmark complete. Per-run summaries: $(BENCHMARK_DIR)/*.log"
