// Included beside the checkpoint metadata and placement policy in model.cpp.
// Each source must be a unique writer, already in the requested on-device type.
// Other formats, TP, adapters and CPU experts keep their original import path.
template<class Mapping>
static void LoadResidentExperts(basellm &model, SafeTensors &files, const Mapping &mapping,
                                std::vector<std::string> &names, int workers) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    auto &weights = model.weight.weight;
    std::unordered_set<std::string> consumed;
    std::vector<q4::io::Slice> slices;
    uint64_t total = 0;
    const bool compact = FastllmCudaNVFP4E4M3GroupedMoeSupported(0);
    auto push = [&](const SafeTensorItem &item, void *dst, bool gpu) {
        slices.push_back({item.fileName, item.data_offsets[0], item.bytes, dst, gpu});
        total += item.bytes;
    };
    auto find = [&](const std::string &key) -> const SafeTensorItem * {
        auto it = files.itmeDict.find(key);
        return it == files.itmeDict.end() ? nullptr : &it->second;
    };
    FastllmCudaSetDevice(0);
    for (const auto &name : names) {
        if (name.find(".mlp.experts.") == std::string::npos || name.rfind("mtp.", 0) == 0)
            continue;
        const bool merge = StringEndWith(name, ".gate_proj.weight");
        if (!merge && !StringEndWith(name, ".down_proj.weight")) continue;
        const std::string base = name.substr(0, name.size() - strlen("gate_proj.weight"));
        const std::string output = merge ? base + "gateup_proj.weight" : name;
        auto destination = GetSpecialWeightSelectedDevice(&model, output);
        if ((destination != "cuda:0" && destination != "cuda") ||
            model.ShouldDelaySpecialWeightCudaMove(output)) continue;
        if (merge && (weights.count(output) || mapping.count(output))) continue;
        if (!weights.count(name)) continue;
        auto &w = weights.at(name);
        const auto type = w.dataType;
        const bool fp4 = type == NVFP4_BLOCK_16_E4M3 && compact;
        const bool fp8 = type == FP8_E4M3;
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
        out.dataDevice = DataDevice::CUDA;
        out.dataDeviceIds = {0};
        out.cudaRepackSource = fp4;
        out.Allocate(false);
        auto *dst = static_cast<unsigned char *>(out.cudaData);
        for (int i = 0; i < count; ++i) {
            const auto &p = part[i];
            push(*p.data, dst + i * raw, true);
            if (p.scale) push(*p.scale, dst + count * raw + i * scales, true);
            if (p.factor) push(*p.factor, out.scales.data() + i * floats, false);
            consumed.insert(keys[i]);
            if (merge) weights.erase(keys[i]);
        }
    }
    if (slices.empty()) return;
    const auto t1 = Clock::now();
    q4::io::read(slices, workers, 0);
    const auto t2 = Clock::now();
    names.erase(std::remove_if(names.begin(), names.end(), [&](const auto &n) {
        return consumed.count(n) || IsSafeTensorQuantAuxTensorName(files, n);
    }), names.end());
    fprintf(stderr, "q4 expert import tensors=%zu MiB=%.1f workers=%d plan=%.3f transfer=%.3f\n",
            consumed.size(), total / 1048576., workers, std::chrono::duration<double>(t1-t0).count(),
            std::chrono::duration<double>(t2-t1).count());
}
