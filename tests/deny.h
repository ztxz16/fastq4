#pragma once
#include "../app/memory.h"
#include <cassert>
#include <cerrno>
#include <cstring>
#include <sys/wait.h>
#include <unistd.h>
#include <thread>

// Check both the status and the failing API. A crash or an unrelated
// allocation in the test setup must not count as an enforcement success.
namespace {
void *volatile sink;
void dies(const char *api, void (*action)(), bool strict = true, bool worker = false) {
    int fds[2];
    assert(pipe(fds) == 0);
    pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        close(fds[0]);
        assert(dup2(fds[1], STDERR_FILENO) >= 0);
        close(fds[1]);
        if (worker) {
            std::thread thread(action);
            fastq4::memory::sealStrict();
            thread.join();
            _exit(0);
        }
        if (strict) fastq4::memory::sealStrict();
        else fastq4::memory::seal(1u << 20);
        action();
        _exit(0);
    }
    close(fds[1]);
    char line[256]{};
    ssize_t n;
    do { n = read(fds[0], line, sizeof(line)-1); } while (n < 0 && errno == EINTR);
    close(fds[0]);
    int status;
    assert(waitpid(child, &status, 0) == child);
    if (n > 0) assert(write(STDERR_FILENO, line, n) == n);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 86);
    constexpr char prefix[] = "fastq4 FATAL allocation after seal: ";
    assert(!strncmp(line, prefix, sizeof(prefix)-1));
    auto message = line + sizeof(prefix)-1;
    assert(!strncmp(message, api, strlen(api)) && message[strlen(api)] == ' ');
}
}
