#pragma once
#include "engine.h"
#include <functional>
#include "tokenizer.h"
namespace fastq4 {
struct Options {
    bool pathStats = false;
    Plan plan;
    Sample sample;
    Images images;
    std::string prompt, system, ids, effort = "auto", bind = "127.0.0.1", modelName = "qwen4";
    bool raw = false, encodeOnly = false, benchmark = false, outputIds = false;
    int runs = 1, parallel = 1, port = 0;
};
void serve(const Options &, Engine &, const Tokenizer &, const std::function<void()> &warm);
int strictService(const Options &);
void reportMemory();
}
