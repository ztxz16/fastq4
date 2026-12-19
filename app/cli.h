#pragma once
#include "engine.h"
#include "tokenizer.h"
namespace q4 {
struct Options {
    Plan plan;
    Sample sample;
    std::string prompt, system, ids, effort = "high", bind = "127.0.0.1";
    bool raw = false, encodeOnly = false, benchmark = false, outputIds = false;
    int runs = 1, parallel = 1, port = 0;
};
void serve(const Options &, Engine &, const Tokenizer &);
void reportMemory();
}
