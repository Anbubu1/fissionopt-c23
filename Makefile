OPT       ?= -O3 -march=native -DNDEBUG -fno-math-errno
DIBNN_OPT ?= -O3 -march=native
PREFIX    ?= /usr/local
TARGET    := fissionopt
BUILD_DIR := build

DEPS_DIR   := deps
DIBNN_SRC  := $(DEPS_DIR)/dibnn/src
INI_DIR    := $(DEPS_DIR)/inih
DIBNN_LIB  := $(DIBNN_SRC)/libdibnn.a
DIBNN_NNLS := $(DIBNN_SRC)/nnls.o
DIBNN_HDRS := $(DIBNN_SRC)/dib_ff.h $(DIBNN_SRC)/dib_ff_tools.h $(DIBNN_SRC)/nnls.f
INI_FILES  := $(INI_DIR)/ini.c $(INI_DIR)/ini.h

GSL_CFLAGS := $(shell pkg-config --cflags gsl)
GSL_LIBS   := $(shell pkg-config --libs gsl)

DIBNN_OPENMP ?=
DIBNN_ARGS := CC="$(CC)" \
	CFLAGS="$(DIBNN_OPT) $(GSL_CFLAGS) $(DIBNN_OPENMP) -Wno-error=int-conversion -Wno-error=incompatible-pointer-types" \
	FFLAGS="$(DIBNN_OPT) $(DIBNN_OPENMP) -std=legacy -fallow-argument-mismatch"

CPPFLAGS += -Isrc -isystem $(DIBNN_SRC) -isystem $(INI_DIR) $(GSL_CFLAGS) -D_POSIX_C_SOURCE=200809L
CFLAGS   += -std=c23 -MMD -MP -g $(OPT)
WARN     := -Wall -Wextra -Wpedantic -Wconversion -Wshadow
LDLIBS   += $(GSL_LIBS) -lgfortran

APP_SOURCES := main fission opt net config checkpoint
OBJECTS     := $(APP_SOURCES:%=$(BUILD_DIR)/%.o) $(BUILD_DIR)/ini.o

.PHONY: all clean deps check-deps install
all: $(TARGET)

$(TARGET): $(OBJECTS) $(DIBNN_LIB) $(DIBNN_NNLS)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR):
	mkdir -p $@

$(BUILD_DIR)/%.o: src/%.c | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@

$(BUILD_DIR)/ini.o: $(INI_FILES) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $(INI_DIR)/ini.c -o $@

$(DIBNN_LIB): $(DIBNN_HDRS)
	$(MAKE) -C $(DIBNN_SRC) $(DIBNN_ARGS) libdibnn.a

$(DIBNN_NNLS): $(DIBNN_HDRS)
	$(MAKE) -C $(DIBNN_SRC) $(DIBNN_ARGS) nnls.o

$(DIBNN_HDRS) $(INI_FILES):
	@echo "missing $@; run 'make deps'" >&2; exit 1

check-deps: $(DIBNN_HDRS) $(INI_FILES)
	@pkg-config --exists gsl || { echo "GSL development files are required (pkg-config gsl)" >&2; exit 1; }

deps:
	@test -d $(DEPS_DIR)/dibnn || git clone https://git.code.sf.net/p/dibnn/code $(DEPS_DIR)/dibnn
	@test -d $(INI_DIR) || git clone https://github.com/benhoyt/inih $(INI_DIR)

install: $(TARGET)
	install -Dm755 $(TARGET) $(DESTDIR)$(PREFIX)/bin/$(TARGET)

clean:
	rm -rf $(BUILD_DIR) $(TARGET)

-include $(OBJECTS:.o=.d)