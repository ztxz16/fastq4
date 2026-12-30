// Only file offsets and immutable destination addresses cross the asynchronous
// boundary. Metadata changes and model callbacks stay on the loader thread.
struct TpReadGroup {
    const std::set<std::string> &names;
    std::future<void> ready;
    std::vector<std::string> staged;
};

// Included beside the checkpoint metadata and placement policy in model.cpp.
// Each source must have a unique destination. Packed BF16 experts use
// an in-place conversion in the read window before the final upload.
// Streaming TP reads one group into its final merged host layout. The usual
// group callback still owns splitting and publishing all rank-local shards.
template<class Mapping>
static std::future<void> LoadResidentWeights(ModelRuntime &model, SafeTensors &files, const Mapping &mapping,
                                std::vector<std::string> &names, int workers, fastq4::Placement *plan,
                                TpReadGroup *tpGroup = nullptr) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    auto &weights = model.weight.weight;
    std::unordered_set<std::string> consumed;
    std::vector<fastq4::io::Slice> slices;
    uint64_t total = 0;
    std::vector<Data *> toPack;
    std::vector<unsigned char *> mappedTargets;
    std::vector<std::string> staged;
    bool importedHostWeights = false;
    const bool single = model.deviceMap.size() == 1 && (!plan || plan->options.tp == 1);
    size_t pendingBytes = 0;
    size_t publishBytes = size_t(4) << 30;
#ifdef _WIN32
    // WDDM also charges the device cache against the system commit limit.
    // Retire GPU-only expert copies in small batches during exchange loading.
    if (single && !tpGroup && MoeExchangeLimit()) publishBytes = size_t(128) << 20;
#endif
    auto publish = [&] {
        fastq4::io::read(slices, workers, 0);
        slices.clear();
        // The hybrid expert cache may take ownership of the final CPU slab.
        // Publish complete matrices only after the read barrier.
        for (const auto &key : staged) model.OnWeightLoaded(key, {});
        staged.clear();
        pendingBytes = 0;
    };
    Q4CudaSetDevice(0);
    const bool tiled = Q4CudaRuntimeArch() == 120;
    const bool compact = Q4CudaNVFP4E4M3GroupedMoeSupported(0);
    auto push = [&](const SafeTensorItem &item, void *dst, bool gpu) {
        slices.push_back({item.fileName, item.data_offsets[0], item.bytes, dst, gpu});
        total += item.bytes;
        pendingBytes += item.bytes;
    };
    auto find = [&](const std::string &key) -> const SafeTensorItem * {
        auto it = files.items.find(key);
        // The direct reader only understands physical file offsets, including for scales.
        return it == files.items.end() || it->second.source ? nullptr : &it->second;
    };
    auto allocate = [&](Data &out, bool host) {
        void *external = nullptr;
        auto *mapped = !host && single && plan ? static_cast<unsigned char *>(
            plan->place(out.GetBytes(), external)) : nullptr;
        if (external) {
            out.cudaData = external;
            out.cudaDataBorrowed = true;
            out.expansionSize = out.Count(0);
            out.expansionBytes = out.GetBytes();
        } else out.Allocate(false);
        return mapped;
    };
    // Keep the two stacked tensors per layer for grouped prefill. Decode
    // gets non-owning expert views. Convert in the read window exactly as
    // in the generic loader, with no second copy of the layer on the host.
    if (single && !tpGroup && plan && plan->packedExperts) {
        int layers = 0;
        for (const auto &gate : names) {
            if (!StringEndWith(gate, ".mlp.experts.gate_up_proj") || gate.rfind("mtp.", 0) == 0)
                continue;
            const auto base = gate.substr(0, gate.size() - strlen("gate_up_proj"));
            const auto down = base + "down_proj";
            const auto *g = find(gate), *d = find(down);
            if (!g || !d || g->dtype != "BF16" || d->dtype != "BF16" ||
                !model.moeLinears.count(gate) || !model.moeLinears.count(down) ||
                !weights.count(gate) || !weights.count(down) ||
                weights.at(gate).dataType != FLOAT16 || weights.at(down).dataType != FLOAT16)
                throw std::runtime_error("unsupported stacked BF16 experts: " + base);
            const auto &shape = d->intShape;
            if (shape.size() != 3 || shape[0] != model.num_experts || shape[1] != model.embed_dim ||
                shape[0] != 256 || shape[1] != 2048 || shape[2] != 512 ||
                g->intShape != std::vector<int>{shape[0], 2 * shape[2], shape[1]} ||
                d->bytes != uint64_t(shape[0]) * shape[1] * shape[2] * 2 || g->bytes != 2 * d->bytes)
                throw std::runtime_error("inconsistent packed experts: " + base);
            for (auto *src : {g, d}) {
                auto &stack = weights.at(src == g ? gate : down);
                if (stack.dims != src->intShape || stack.GetBytes() != src->bytes)
                    throw std::runtime_error("invalid packed expert storage: " + base);
                stack.dataDevice = DataDevice::CUDA;
                stack.dataDeviceIds = {0};
                auto *mapped = allocate(stack, false);
                slices.push_back({src->fileName, src->data_offsets[0], src->bytes,
                    mapped ? mapped : stack.cudaData, !mapped, [](void *dst, uint64_t bytes) {
                        auto *p = static_cast<uint8_t *>(dst);
                        ConvertDataType(p, BFLOAT16, p, FLOAT16, bytes / 2);
                    }});
                total += src->bytes;
                for (int i = 0; i < shape[0]; ++i) {
                    const auto key = base + std::to_string(i) +
                        (src == g ? ".gateup_proj.weight" : ".down_proj.weight");
                    const auto device = GetSpecialWeightSelectedDevice(&model, key);
                    if (weights.count(key) || (device != "cuda:0" && device != "cuda") ||
                        model.ShouldDelaySpecialWeightCudaMove(key))
                        throw std::runtime_error("invalid packed expert destination: " + key);
                    model.weight.AddEmptyWeight(key, {src->intShape[1], src->intShape[2]}, FLOAT16);
                    auto &out = weights.at(key);
                    out.weightType = WeightType::LINEAR;
                    out.dataDevice = DataDevice::CUDA;
                    out.dataDeviceIds = {0};
                    out.cudaData = static_cast<uint8_t *>(stack.cudaData) + i * out.GetBytes();
                    out.cudaDataBorrowed = true;
                    out.expansionSize = out.Count(0);
                    out.expansionBytes = out.GetBytes();
                }
            }
            consumed.insert(gate);
            consumed.insert(down);
            ++layers;
        }
        if (layers != model.block_cnt) throw std::runtime_error("incomplete stacked BF16 experts");
    }
    for (const auto &name : names) {
        if (name.find(".mlp.experts.") == std::string::npos || (!tpGroup && name.rfind("mtp.", 0) == 0))
            continue;
        const bool merge = StringEndWith(name, ".gate_proj.weight");
        if (!merge && !StringEndWith(name, ".down_proj.weight")) continue;
        const std::string base = name.substr(0, name.size() - strlen("gate_proj.weight"));
        const std::string output = merge ? base + "gateup_proj.weight" : name;
        auto destination = tpGroup ? "cpu" : GetSpecialWeightSelectedDevice(&model, output);
        const bool host = tpGroup || (single && IsSharedHostMoeDevice(destination));
        if (!host && ((destination != "cuda:0" && destination != "cuda") ||
                      model.ShouldDelaySpecialWeightCudaMove(output))) continue;
        if (merge && (weights.count(output) || mapping.count(output))) continue;
        if (!weights.count(name)) continue;
        auto &w = weights.at(name);
        const auto type = w.dataType;
        const bool fp4 = type == NVFP4_BLOCK_16_E4M3 && (host || (compact && tiled));
        const bool fp8 = type == FP8_E4M3;
        if (tpGroup && (!model.ShouldDelaySpecialWeightCudaMove(output) ||
            (merge && !tpGroup->names.count(base + "up_proj.weight")))) continue;
        if (!fp4 && !fp8 && type != BFLOAT16 && type != FLOAT16) continue;
        if (w.dims.size() != 2 || w.dims[0] <= 0 || w.dims[1] <= 0) continue;
        const int rows = w.dims[0], cols = w.dims[1], count = merge ? 2 : 1;
        if ((fp4 && cols % 16) || (fp8 && (rows % 128 || cols % 128)) ||
            rows > INT_MAX / count) continue;
        uint64_t elements = uint64_t(rows) * cols;
        uint64_t raw = fp4 ? elements / 2 : fp8 ? elements : elements * 2;
        uint64_t scales = fp4 ? elements / 16 : 0;
        uint64_t floats = fp4 ? 1 : fp8 ? elements / (128 * 128) : 0;

        struct Part { const SafeTensorItem *data, *scale, *factor; };
        Part part[2]{};
        const std::string keys[2] = {name, base + "up_proj.weight"};
        auto valid = [&](int i) {
            auto &key = keys[i];
            auto it = mapping.find(key);
            if (it == mapping.end() || it->second.size() != 1 || it->second.front().first != key ||
                !weights.count(key) || weights.at(key).dims != w.dims ||
                weights.at(key).dataType != type || !model.moeLinears.count(key)) return false;
            auto &p = part[i];
            p.data = find(key);
            if (!p.data || p.data->bytes != raw || p.data->intShape.size() != 2 ||
                p.data->intShape[0] != rows || p.data->intShape[1] != (fp4 ? cols / 2 : cols))
                return false;
            if (fp4) {
                p.scale = find(key + "_scale");
                p.factor = find(key + "_scale_2");
                return (p.data->dtype == "U8" || p.data->dtype == "I8") &&
                    p.scale && p.scale->bytes == scales && p.scale->dtype == "F8_E4M3" &&
                    p.scale->intShape == std::vector<int>{rows, cols / 16} &&
                    p.factor && p.factor->bytes == 4 && p.factor->dtype == "F32";
            }
            if (fp8) {
                p.factor = find(key + "_scale_inv");
                return p.data->dtype == "F8_E4M3" && p.factor && p.factor->dtype == "F32" &&
                    p.factor->bytes == 4 * floats &&
                    p.factor->intShape == std::vector<int>{rows / 128, cols / 128};
            }
            return p.data->dtype == (type == BFLOAT16 ? "BF16" : "F16");
        };
        if (!valid(0) || (merge && !valid(1))) continue;
        if (merge) model.weight.AddEmptyWeight(output, {count * rows, cols}, type);
        auto &out = weights.at(output);
        if (out.GetBytes() != count * (raw + scales))
            throw std::runtime_error("unexpected expert layout: " + output);
        out.weightType = WeightType::LINEAR;
        if (fp4 || fp8) {
            out.blockK = fp4 ? 1 : 128;
            out.blockM = fp4 ? 16 : 128;
            out.scales.resize(floats * count);
        }
        if (!host) {
            out.dataDevice = DataDevice::CUDA;
            out.dataDeviceIds = {0};
        } else {
            out.dataDevice = DataDevice::CPU;
            importedHostWeights = true;
            staged.push_back(output);
        }
        if (fp4 && !host) {
            // The final allocation also holds one FP32 multiplier per tile.
            out.dataType = NVFP4_BLOCK_16_S884_E4M3;
            out.UpdateUnitSize();
            toPack.push_back(&out);
        }
        auto *mapped = allocate(out, host);
        if (fp4 && !host) mappedTargets.push_back(mapped);
        auto *dst = mapped ? mapped : host ? out.cpuData : static_cast<unsigned char *>(out.cudaData);
        for (int i = 0; i < count; ++i) {
            const auto &p = part[i];
            push(*p.data, dst + i * raw, !host && !mapped);
            if (p.scale) push(*p.scale, dst + count * raw + i * scales, !host && !mapped);
            if (p.factor) push(*p.factor, out.scales.data() + i * floats, false);
            consumed.insert(keys[i]);
            if (merge) weights.erase(keys[i]);
        }
        // Bound temporary host residency when the exchange cache consumes
        // and retires matrices. Keep the single-GPU path in one sorted plan.
        if (host && !tpGroup && pendingBytes >= publishBytes) publish();
    }
    if (!total) return {};
    names.erase(std::remove_if(names.begin(), names.end(), [&](const auto &n) {
        return consumed.count(n) || IsSafeTensorQuantAuxTensorName(files, n);
    }), names.end());

    if (tpGroup) {
        tpGroup->staged = std::move(staged);
        return std::async(std::launch::async, [slices = std::move(slices), workers]() mutable {
            fastq4::io::read(slices, workers, -1);
        });
    }

    // No other worker may consume or erase a destination while DMA is in
    // flight. Only overlap a fully resident, single-device import once all
    // expert inputs have been removed from the generic reader queue.
    const bool overlap = single && plan && plan->automatic && !plan->hybrid &&
        !importedHostWeights && GetThreads() >= 16 &&
        std::none_of(names.begin(), names.end(), [](const auto &name) {
            return name.find(".mlp.experts.") != std::string::npos;
        });
    if (overlap) workers = std::min(workers, GetThreads() / 2);
    else publish();
    if (plan && plan->mapped)
        fprintf(stderr,"fastq4 fixed expert storage peer=%d mapped=%.1f MiB slabs=%zu\n",
                plan->peer, double(plan->mapped)/(1<<20),plan->backing.size());
    // Own the descriptors until all reads and device packing have completed.
    // The caller joins before publishing any layer or destroying the model.
    auto finish = [slices = std::move(slices), toPack = std::move(toPack),
                   mappedTargets = std::move(mappedTargets), count = consumed.size(),
                   total, workers, t0]() mutable {
        if (!slices.empty()) fastq4::io::read(slices, workers, 0);
        std::vector<fastq4::io::Planar> jobs;
        for (auto *w : toPack)
            jobs.push_back({static_cast<uint8_t *>(w->cudaData), w->dims[0], w->dims[1],
                            w->scales.front(), w->scales.back(), mappedTargets[jobs.size()]});
        if (fastq4::io::packExperts(jobs)) {
            for (auto *w : toPack) w->scales.clear();
        } else {
            for (auto *w : toPack) {
                w->dataType = NVFP4_BLOCK_16_E4M3;
                w->UpdateUnitSize();
            }
        }
        const auto elapsed = std::chrono::duration<double>(Clock::now() - t0).count();
        fprintf(stderr, "fastq4 direct import tensors=%zu MiB=%.1f workers=%d seconds=%.3f\n",
                count, total / 1048576., workers, elapsed);
    };
    if (overlap) return std::async(std::launch::async, std::move(finish));
    finish();
    return {};
}
