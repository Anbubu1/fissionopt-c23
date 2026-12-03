#pragma once

#include "optimizer.h"

[[nodiscard]] int checkpoint_save(const char *path, const Opt *opt,
    const Settings *settings, char *error, size_t error_size);
[[nodiscard]] int checkpoint_load(const char *path, Opt **out,
    Settings *settings, char *error, size_t error_size);
