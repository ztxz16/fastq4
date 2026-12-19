#pragma once
#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <unistd.h>
#include <arpa/inet.h>

namespace fastq4::http {
struct Socket {
    int fd;
    explicit Socket(int fd) : fd(fd) {}
    Socket(const Socket &) = delete;
    ~Socket() { if (fd >= 0) close(fd); }
    bool send(std::string_view data) const {
        while (!data.empty()) {
            ssize_t n = ::send(fd, data.data(), data.size(), MSG_NOSIGNAL);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            data.remove_prefix(size_t(n));
        }
        return true;
    }
    void reply(std::string_view status, const std::string &json) const {
        send("HTTP/1.1 " + std::string(status) + "\r\nContent-Type: application/json; charset=utf-8\r\n"
             "Connection: close\r\nContent-Length: " + std::to_string(json.size()) + "\r\n\r\n" + json);
    }
};
struct Request {
    std::string action, body;
    explicit Request(const Socket &client) {
        constexpr size_t maxHeader = 16384, maxBody = 4 << 20;
        timeval timeout{30,0};
        setsockopt(client.fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        setsockopt(client.fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
        std::string data;
        auto more = [&]() {
            char buffer[8192];
            ssize_t count;
            do { count = recv(client.fd, buffer, sizeof(buffer), 0); } while (count < 0 && errno == EINTR);
            if (count <= 0) throw std::runtime_error("incomplete HTTP request");
            data.append(buffer, size_t(count));
        };
        size_t e;
        while ((e = data.find("\r\n\r\n")) == data.npos) {
            if (data.size() >= maxHeader) throw std::invalid_argument("header too large");
            more();
        }
        if (e > maxHeader) throw std::invalid_argument("header too large");
        auto pos = data.find("\r\n");
        auto protocol = data.find(" HTTP/1.");
        if (protocol > pos) throw std::invalid_argument("expected HTTP/1.x");
        action = data.substr(0, protocol);
        size_t length = 0;
        bool specified = false;
        while (pos < e) {
            pos += 2;
            auto end = data.find("\r\n", pos);
            auto sep = data.find(':', pos);
            if (sep >= end) throw std::invalid_argument("bad header");
            auto key = data.substr(pos, sep - pos);
            std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return std::tolower(c); });
            if (key == "transfer-encoding") throw std::invalid_argument("use Content-Length");
            if (key == "content-length") {
                auto start = data.find_first_not_of(" \t", sep + 1);
                if (specified || start >= end) throw std::invalid_argument("invalid Content-Length");
                auto n = std::from_chars(data.data() + start, data.data() + end, length);
                if (n.ec != std::errc() || n.ptr != data.data() + end || length > maxBody)
                    throw std::invalid_argument("bad or oversized body");
                specified = true;
            }
            pos = end;
        }
        if (action.rfind("POST ", 0) == 0 && !specified) throw std::invalid_argument("missing size");
        while (data.size() < e + 4 + length) more();
        body = data.substr(e + 4, length);
    }
};
inline int listen(const std::string &bind, int port) {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    if (inet_pton(AF_INET, bind.c_str(), &addr.sin_addr) != 1)
        throw std::invalid_argument("invalid --bind address");
    Socket listener(socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0));
    int opt = 1;
    setsockopt(listener.fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    if (::bind(listener.fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) || ::listen(listener.fd, 128))
        throw std::runtime_error("listen: " + std::string(std::strerror(errno)));
    int fd = listener.fd;
    listener.fd = -1;
    return fd;
}
}
