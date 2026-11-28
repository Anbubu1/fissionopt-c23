OPT       ?= -O3 -march=native -DNDEBUG -fno-math-errno -flto -ffast-math -funroll-loops -fno-semantic-interposition
PREFIX    ?= /usr/local
TARGET    := fissionopt
BUILD_DIR := build

DEPS_DIR := deps
INI_DIR  := $(DEPS_DIR)/inih
INI_FILES := $(INI_DIR)/ini.c $(INI_DIR)/ini.h

CPPFLAGS += -Isrc -isystem $(INI_DIR) -D_POSIX_C_SOURCE=200809L
CFLAGS   += -std=c23 -MMD -MP -g $(OPT)
WARN     := -Wall -Wextra -Wpedantic -Wconversion -Wshadow
LDLIBS   += -lm

APP_SOURCES := main fission opt net config checkpoint
OBJECTS     := $(APP_SOURCES:%=$(BUILD_DIR)/%.o) $(BUILD_DIR)/ini.o

.PHONY: all clean deps check-deps install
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
