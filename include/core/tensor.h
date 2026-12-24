#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include <new>
#include <stdexcept>

namespace flrt::kv { struct KvMemConfig; }

namespace q4core {
    struct RopeConfig;
    class Data;
    class CudaWorkspace;
    namespace qwen4 { struct CudaHeadStorage; }
    struct WeightMap;
    struct GenerationConfig;
    struct LastTokensUnit;
    struct LastTokensManager;
    struct AliveThreadPool;

    template<typename T, std::size_t Alignment>
    class alignedAllocator {
    public:
        using value_type = T;

        T* allocate(std::size_t n) {
            if (n > SIZE_MAX / sizeof(T)) throw std::bad_array_new_length();
            return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(Alignment)));
        }

        void deallocate(T* p, std::size_t) noexcept {
            ::operator delete(p, std::align_val_t(Alignment));
        }

        template<typename U>
        struct rebind {
            using other = alignedAllocator<U, Alignment>;
        };
    };

    struct LowBitConfig {
        int bit;
        float min, max;
        uint8_t zeroPoint;
        float scale;
        int type; // 0: 有zero点 1: 不需要zero点

        LowBitConfig(float min, float max, int bit, int type) {
            this->min = min;
            this->max = max;
            this->bit = bit;
            this->type = type;
            Reset();
        }

        LowBitConfig () {

        }

        void Reset() {
            /*if (type == 1) {
                this->scale = (max - min) / 15.0;
                return;
            }*/
            /*if (type == 1) {
                this->scale = std::max(fabs(max), fabs(min)) / 7.0;
                this->min = this->scale * (-7.0);
                return;
            }*/
            min = std::min(min, 0.f);
            max = std::max(max, 0.f);

            const float qmin = 0;
            const float qmax = (1 << bit) - 1;
            scale = (max - min) / (qmax - qmin);
            const float initial_zero_point = qmin - min / scale;
            zeroPoint = 0;
            if (initial_zero_point < qmin) {
                zeroPoint = qmin;
            } else if (initial_zero_point > qmax) {
                zeroPoint = qmax;
            } else {
                zeroPoint = static_cast<uint8_t>(std::round(initial_zero_point));
            }

            if (type == 1) {
                this->min = -this->scale * zeroPoint;
                return;
            }
        }

        uint8_t quantization(const float &realNumber) const {
            if (type == 0) {
                return (uint8_t) (std::min((double) ((1 << bit) - 1),
                                           (double) std::max(realNumber / scale + zeroPoint + 0.5, 0.0)));
            } else {
                return (uint8_t) (std::max(0.f, std::min(15.f, (realNumber - min) / scale + 0.5f)));
            }
        }

        float invQuantization(const uint8_t &qNumber) const {
            if (type == 0) {
                return (scale * ((float) qNumber - (float) zeroPoint));
            } else {
                return min + scale * qNumber;
            }
        }
    };

    enum DataType {
        FLOAT32 = 0, BFLOAT16 = 1, INT16 = 2, INT8 = 3, INT4 = 4, INT2 = 5, BIT = 6, FLOAT16 = 7,
        INT4_NOZERO = 8, // 不用zeroPoint的int4, floatValue = min + uint4Value * scale
        INT4_GROUP = 9, // 不用zeroPoint的int4, floatValue = min + uint4Value * scale, 且使用分组量化
        FP8_E4M3 = 10,
        INT2_GROUP = 11, // 不用zeroPoint的int2, floatValue = min + uint2Value * scale, 且使用分组量化
        BASE3_GROUP = 12, // 三元量化，-1 0 1
        INT32 = 13, // int32
        NVFP4 = 14, // packed fp4 e2m1 + compact e8m0 block scales
        FP4_E2M1 = 15, // KV-only: each page has packed E2M1 then E4M3 block-16 scales
        EXL3 = 16, // source EXL3 trellis + input/output scales; blockK=2*bits, blockM=projection count
        INT32PARAM = 100, // int32的参数，这种类型的数据永远存在CPU上
        FP8_E4M3_BLOCK_128 = 1000, // fp8e4m3, block = 128
        AWQ_4BIT_128 = 1001, // awq, bits = 4, group = 128
        INT4_PERCHANNEL = 1002, // int4, per channel量化
        FP8_E4M3_PERCHANNEL = 1003, // fp8, per channel量化
        INT4_GROUP128 = 1004, // int4, per group量化，group = 128
        INT8_PERCHANNEL = 1005, // int8, per channel量化
        NVFP4_BLOCK_16 = 1006, // packed fp4 e2m1, blockM = 16, inline float scale per block
        NVFP4_BLOCK_16_E8M0 = 1007, // packed fp4 e2m1, blockM = 16, inline e8m0 scale per block
        // Symmetric group-32 INT4. Four groups form one compact block:
        // [up to 4 * 16 packed INT4 bytes] [the corresponding BF16 scales].
        // The final partial block has no padding. The implicit zero point is 8.
        INT4_GROUP32 = 1008,
        // Internal NUMA layout for NVFP4 blockM=32 weights:
        // [16 packed fp4 bytes] [one inline E8M0 scale byte].
        NVFP4_BLOCK_32_E8M0 = 1009,
        // Compact, lossless safetensors NVFP4 layout. Packed E2M1 weights are
        // followed by planar raw E4M3 block-16 scales. Tensor-level dequant
        // multipliers are retained in Data::scales.
        NVFP4_BLOCK_16_E4M3 = 1010,
        // Internal NUMA layout: each 32-row tile stores packed block-16
        // weights, then FP32 scales, retaining gate/up row interleaving.
        NVFP4_BLOCK_16_PLANAR = 1011,
        // Internal CPU row layout: one FP32 global multiplier followed by
        // [8 packed E2M1 bytes, 1 raw E4M3 scale byte] per block of 16.
        NVFP4_BLOCK_16_E4M3_PACKED = 1012,
        // Resident Volta expert matrix: TurboMind s884 E2M1 stripes followed by FP16 scales.
        NVFP4_BLOCK_16_S884 = 1013,
        FP8_E4M3_MARLIN = 1014, // Resident 128x128 block-scaled expert, Marlin byte order.
        // Resident Volta expert matrix: pair-group uint4 s884 E2M1 + tile-contiguous uint16 E4M3 scales + per-tile FP32 global scales.
        NVFP4_BLOCK_16_S884_E4M3 = 1015,
        INF_INT8_PERCHANNEL = 2000, // 推理用的int8, per channel量化
        INF_INT8_GROUP128 = 2001, // 推理用的int8, per group量化，group = 128
        INF_INT8_GROUP32 = 2002, // 推理用的int8, per group量化，group = 32
        DATA_GGUF_FORMAT = 9999, DATA_GGUF_FORMAT_END = 19999, // [DATA_GGUF_FORMAT, DATA_GGUF_FORMAT_END]之间为GGUF格式的数据，ggml_type = type - DATA_FFUF_FORMAT
        DATA_AUTO_NONE = 99999, DATA_AUTO_LINEAR, DATA_AUTO_EMBEDDING, DATA_AUTO_CONV,
        DATA_AUTO_SOURCE // auto keeps scaled FP8 source weights, otherwise uses FLOAT16
    };

    std::string GetDataTypeName(DataType type);

    size_t GetDataBytes(DataType type, size_t rows, size_t columns);
    constexpr size_t INT4_GROUP32_GROUP_SIZE = 32;
    constexpr size_t INT4_GROUP32_PACKED_BYTES = 16;
    constexpr size_t INT4_GROUP32_BLOCK_GROUPS = 4;

    // INT4_GROUP32 keeps four packed groups together before their four scales.
    // These helpers also handle the final 1-3 group block without padding.
    inline size_t GetInt4Group32DataOffset(size_t group, size_t groups) {
        (void)groups;
        const size_t block = group / INT4_GROUP32_BLOCK_GROUPS;
        const size_t inBlock = group % INT4_GROUP32_BLOCK_GROUPS;
        return block * INT4_GROUP32_BLOCK_GROUPS *
                   (INT4_GROUP32_PACKED_BYTES + sizeof(uint16_t)) +
               inBlock * INT4_GROUP32_PACKED_BYTES;
    }

    inline size_t GetInt4Group32ScaleOffset(size_t group, size_t groups) {
        const size_t block = group / INT4_GROUP32_BLOCK_GROUPS;
        const size_t inBlock = group % INT4_GROUP32_BLOCK_GROUPS;
        const size_t blockBegin = block * INT4_GROUP32_BLOCK_GROUPS;
        const size_t blockGroups = std::min(
            INT4_GROUP32_BLOCK_GROUPS, groups - blockBegin);
        return block * INT4_GROUP32_BLOCK_GROUPS *
                   (INT4_GROUP32_PACKED_BYTES + sizeof(uint16_t)) +
               blockGroups * INT4_GROUP32_PACKED_BYTES +
               inBlock * sizeof(uint16_t);
    }

    size_t GetNVFP4WeightBytes(size_t rows, size_t columns);
    size_t GetNVFP4ScaleBytes(size_t rows, size_t columns, int blockK, int blockM);
    size_t GetNVFP4StorageBytes(size_t rows, size_t columns, int blockK, int blockM);
    uint8_t *GetNVFP4ScaleData(Data &data);
    const uint8_t *GetNVFP4ScaleData(const Data &data);
    float NVFP4E8M0ScaleToFloat(uint8_t v);
    constexpr int NVFP4_PLANAR_TILE_ROWS = 32;
    #ifdef __CUDACC__
    __host__ __device__
    #endif
    inline size_t NVFP4PlanarWeightOffset(int row, int blocks, int block = 0) {
        return size_t(row / NVFP4_PLANAR_TILE_ROWS) * NVFP4_PLANAR_TILE_ROWS * blocks * 12 +
            (size_t(row % NVFP4_PLANAR_TILE_ROWS) * blocks + block) * 8;
    }
    #ifdef __CUDACC__
    __host__ __device__
    #endif
    inline size_t NVFP4PlanarScaleOffset(int row, int blocks, int block = 0) {
        return size_t(row / NVFP4_PLANAR_TILE_ROWS) * NVFP4_PLANAR_TILE_ROWS * blocks * 12 +
            size_t(NVFP4_PLANAR_TILE_ROWS) * blocks * 8 +
            (size_t(row % NVFP4_PLANAR_TILE_ROWS) * blocks + block) * sizeof(float);
    }
    void PackCompactE4M3NVFP4Block16Rows(
        int rows, int columns, const uint8_t *weights,
        const uint8_t *scaleBytes,
        const std::vector<float> &globalScales,
        int blockK, int blockM, uint8_t *destination,
        int destinationRowStart, int destinationRows,
        bool crossSwiglu = false, bool planar = false, bool compactScales = false);
    void ConvertCompactE4M3NVFP4ToBlock16(
        Data &data, bool crossSwiglu = false);

    enum DataDevice {
        CPU = 0, CUDA = 1
    };

    struct DiskWeightPart {
        std::string fileName;
        long long fileOffset = 0;
        uint64_t bytes = 0;
        DataType sourceDataType = DataType::FLOAT32;
        std::vector <int> dims;
        bool isScalePart = false;
        uint64_t scaleOffset = 0;
    };

    enum WeightType {
        NONE = 0, LINEAR = 1, EMBEDDING = 2, CONV2D = 3, CONV1D = 4, AUTO = 99999
    };

    enum TensorParallelLayoutType {
        TP_LAYOUT_NONE = 0,       // 不使用 tensor parallel 布局，按普通单份张量处理
        TP_LAYOUT_REPLICATED = 1, // 多卡各持有一份完整副本
        TP_LAYOUT_SHARDED = 2     // 多卡沿 tpAxis 切分，每卡只持有部分数据
    };

    enum TensorParallelLinearType {
        TP_LINEAR_NONE = 0,
        TP_LINEAR_ROW = 1,
        TP_LINEAR_COLUMN = 2
    };

    enum TensorParallelPackType {
        TP_PACK_NONE = 0,
        TP_PACK_GATEUP = 1,
        TP_PACK_QKV = 2
    };

    struct FileMmap {
    public:
        FileMmap(const std::string &path);
        ~FileMmap();

        char *data;
        size_t size;
    };

    struct ModelLoader {
        ModelLoader(const char *buffer, size_t size) : data(buffer), size(size), ptr(buffer) {}

        int64_t tell() const { return ptr - data; }

        void seek(int64_t offset, int whence);

        template <typename T>
        T read_basic() {
            T obj = *(T *)ptr;
            ptr += sizeof(T);
            return obj;
        }

        std::string ReadString();
        int ReadInt();
        float ReadFloat();
        uint8_t* ReadBytes(uint64_t bytes);

        const char *const data;
        size_t size;
        const char *ptr;
    };

    class PagedCacheManager;
    using flrt::kv::KvMemConfig;
    class KvMemCache;

    class Data {
    public:
        bool isFake = false; // 没有创建空间，指向别的data（无需销毁）

        long long cacheUid = 0; // 用来标注Cache id
        bool isKVCache = false; // 是否是KV Cache TODO: 做一些KVCache的管理
        // Naive DSA: the key row ends in 128 E4M3 values + FP32 scale,
        // padded to 144 bytes so the main attention row remains aligned.
        bool kvCacheFp8Indexer = false;
        bool isLinearAttention = false; // 是否是线性attention的缓存（永远保持同样的形状）
        bool isLinearAttentionTransposed = false; // 线性attention recurrent state是否物理存成[V,K]

        // Paged KV Cache的相关信息
        // 当isKVCache = true且isPagedKVCache = true时，下面这些信息才有意义
        bool isPagedKVCache = false; // 是否是分片的KV Cache
        // Optional request-owned sparse KV storage; pageIndex is a borrowed view.
        std::shared_ptr<const KvMemConfig> kvMemConfig;
        std::shared_ptr<KvMemCache> kvMemCache;
        // Optional lifetime lease for model-owned, borrowed KV storage.
        std::shared_ptr<void> kvStorageOwner;
        int pageLen = 128; // 每个page的长度（token数）
        PagedCacheManager *pagedKVCacheData = nullptr; // 存储kv cached的数据，shape为 [maxPages, pageLen, numHeads, headDim]
        std::vector <int> pageIndex; // 目前使用的Index编号
        int lastPageLen = 0; // 最后一个Page中使用了多少长度

        bool lockInCPU = false; // 如果lock在CPU上，那么不允许移动到其余设备
        WeightType weightType = WeightType::NONE; // 权重类型，NONE代表非权重（或未知权重）

        DataType dataType = DataType::FLOAT32; // 数据类型
        int unitSize, unitSizeDiv = 1; // 单个元素的字节数 = unitSIze / unitSizeDiv

        std::vector <int> dims; // 数据形状
        std::vector <uint64_t> strides; // 跨度

        uint64_t expansionSize = 0; // 扩容后的尺寸
        uint64_t expansionBytes = 0; // 扩容后的字节数
        std::vector <int> expansionDims; // 预扩容的形状
        uint8_t *cpuData = nullptr; // 数据指针

	    void *cudaData = nullptr;
        // Optional eager scratch owner; model weights, KV and graph buffers
        // must never opt in. Allocation slices retain this owner independently.
        std::shared_ptr<CudaWorkspace> cudaWorkspace;
        bool cudaDataBorrowed = false; // cudaData points into another owner and should not be freed directly
        // CUDA head metadata and view lifetime. A live dense view prevents
        // in-place packing of the owner's FP16 allocation.
        mutable std::shared_ptr<qwen4::CudaHeadStorage> cudaHeadStorage;
        bool mappedHostEmbedding = false; // Validated immutable host table, CUDA address is an alias.
        std::vector <void*> extraCudaData;
        std::vector <void*> extraCudaHalfData;

        DataDevice dataDevice = DataDevice::CPU;
        std::vector <int> dataDeviceIds;

        // 以下参数用于量化，对FLOAT数据不适用
        int perChannelAxis = -1; // 沿哪个轴分通道量化，-1代表没有分通道
        int group = -1, groupCnt = -1; // 分组量化，group代表组数，groupCnt代表每组有多少个元素，-1代表不使用分组量化

        // FP8的分组量化， [blockK, blockM]的小矩阵为一组
        int blockK = -1, blockM = -1;

        // 以下为每个通道/分组的量化参数
        // 1. 若不使用分通道量化，那么总组数 = 1
        // 2. 若使用分通道量化，那么总组数 = 通道数
        // 3. 若使用分组量化，那么总组数 = 通道数 * 组数(group)
        std::vector <LowBitConfig> perChannelsConfigs; // perChannelsConfigs[i]代表第i个通道的min, max; 如果没有分通道，perChannelsConfigs[0]代表全局min, max
        std::vector <float> scales, mins;
        std::vector <int> zeros;
        std::vector <int> weightSum; // 作为权重时，有时候需要存一些和加速计算
        // Lazily materialized effective FP32 block scales for the compact
        // E4M3 NVFP4 CPU path. CUDA keeps using the raw one-byte scales. The
        // vector belongs to the weight so queued worker tasks retain a stable
        // data pointer until they finish.
        std::vector <float> cpuNVFP4Scales;

        std::vector <uint16_t> halfScales; // 某些量化方式使用float16的scales

        bool isModelWeight = false; // 是否是模型权重
        std::string name; // weightName
        std::string fileName;
        long long filePos;
        std::shared_ptr<FileMmap> mapFile;
        bool isDiskWeight = false; // 权重仅保留磁盘位置，计算时按需读取
        std::vector <DiskWeightPart> diskWeightParts;

        bool directMemory = false; // 直接分配/释放Memory，不经过缓存
        // Original model weights consumed by a packed backend. Group source
        // allocations by layer so retiring the last source returns its slab.
        bool cudaRepackSource = false;

        bool multiDeviceData = false;
        std::map <int, Data*> multiDeviceDatas;

        TensorParallelLayoutType tpLayout = TP_LAYOUT_NONE;
        int tpAxis = -1;
        std::vector <int> tpGlobalDims;
        std::map <int, std::vector <std::pair <int, int> > > tpRanges;
        TensorParallelLinearType tpLinearType = TP_LINEAR_NONE;
        TensorParallelPackType tpPackType = TP_PACK_NONE;
        int tpQHeads = 0;
        int tpKVHeads = 0;
        int tpHeadDim = 0;
        int tpSplitUnit = 0;

        int weightId;
        bool isRegistered = false;

        bool isBasaltWeight = false; // Select archive-specific prefill defaults for this weight.
        bool isGGUFData = false; // gguf格式的数据
        void *ggmlTensor = nullptr;
        int ggmlType = -1;
        bool IsRepacked = false;
        // CUDA-only in-place NVFP4 row-major codes + tiled E4M3 scales.
        bool cudaNativeNvfp4Layout = false;
        bool disableGGUFRepack = false;
        bool forceGGUFFp32Dequant = false;

        std::vector <uint8_t*> numasData; // numa数据
        // Registered host-MoE shards may use one unbound CPU domain.
        bool hostMoeUnbound = false;
        // True only when RegisterNumas has verified that every inline E8M0
        // scale in an NVFP4 block32 shard can absorb the kernel's 2^64
        // compensation without overflow.  Unknown and ineligible weights
        // remain false and use the generic scale path.
        bool numasNVFP4AllScalesFuseMagic = false;
        bool isPinned = false; // 是否使用pinned memory (page-locked)

        std::vector <int> cpuIntDatas; // 锁定在cpu上的int数据

        Data () {};

        Data (DataType type);

        Data (DataType type, const std::vector <int> &dims); // 构造函数

        Data (DataType type, int ggmlType, const std::vector <int> &dims); // ggml类型

        Data (DataType type, const std::vector <int> &dims, DataDevice device, void *ptr); // 构造函数，使用已有数据地址的Fake data

        // 构造函数，创建好之后从data复制数据
        // data中是原始数据，如果type不是float那么需要量化
        Data (DataType type, const std::vector <int> &dims, const std::vector <float> &data);

        ~Data(); // 析构函数

        Data (const Data &ori); // 深拷贝

        void CreateFromOriData(WeightType weightType, DataType oriDataType, uint8_t *oriData, float *oriMins, float *oriScales,
                int groupCnt = -1, int blockK = -1, int blockM = -1); // 从oriData中创建

        void CopyFrom(const Data &ori); // 复制

        void FakeFrom(const Data &ori, size_t offset); // 将data指针指向ori的data + offset，delete时不销毁

        uint64_t GetBytes() const; // 获取总字节数

        void Allocate(); // 分配内存

        void Allocate(bool zero); // 分配内存，zero=false 时跳过清零

        void Allocate(float v); // 分配内存并初始化

        void Expansion(const std::vector <int> &dims); // 预扩容到相应尺寸

        void MallocSpace(uint64_t size, bool zero = true); // 在设备上分配

        void FreeSpace(); // 回收设备上的内存

        void UpdateUnitSize(); // 更新unitSize

        void Resize(const std::vector <int> &dims); // 更改尺寸

        void Reshape(const std::vector <int> &dims); // 更改尺寸,但不修改数据

        uint64_t Count(int i) const; // dims[i] * strides[i]

        void PrintShape() const; // 输出形状

        std::vector<int> Shape() const;

        void Print(const std::string &name = "") const; // 输出

        void CalcWeightSum(); // 计算WeightSum

        void ToDevice(DataDevice device, bool copyData = true); // 移动到指定device

        void ToDevice(DataDevice device, const std::vector <int> &deviceIds, bool copyData = true); // 移动到指定device

        void ToDevice(void *device, bool copyData = true);

        void ToCudaTemporary(const std::vector <int> &deviceIds, bool copyData, void *stream = nullptr); // 临时移动到cuda

        void FreeCudaTemporary(const std::vector <int> &deviceIds, bool copyData); // 销毁临时移动到cuda的数据

        void Repack(); // 重新打包数据，便于计算

        void SetMapFile(std::shared_ptr<FileMmap> file) {
            mapFile = file;
        }

        void SetKVCache();

        // 计算形成Q4格式需要多少Bytes
        uint64_t GetQ4FormateBytes();

        // 导出成Q4格式
        void ExportQ4Format(uint8_t *bytes);

        // 从Q4格式中创建
        void CreateFromQ4Format(uint8_t *datas, uint64_t len);

        // 普通类型：直接返回dataType, GGUF类型：返回dataType + ggmltype
        DataType GetDataType();

        // 当前权重作为linear的weight时，输入应该是什么类型
        DataType GetLinearActDataType(int batchSize);

        bool IsMappedCudaEmbedding() const {
            return mappedHostEmbedding && dataDevice == CUDA &&
                   cudaDataBorrowed && cpuData && cudaData;
        }

        // GGUF lookup keeps the activation dtype used before native table import.
        DataType GetEmbeddingOutputType(DataType inputType) const {
            return dataType == FLOAT16 && !isGGUFData ? FLOAT16 : inputType;
        }

        bool IsTensorParallel() const;
        bool IsTensorParallelReplicated() const;
        bool IsTensorParallelSharded() const;
        void ClearTensorParallelLayout();
        void ResetMultiDeviceState();
    };

    enum MoeGateType {
        MoeGateSwiglu = 0,
        MoeGateGeglu = 1
    };
    // Quantizing expert activations changes arithmetic. The ordinary overload preserves
    // the model's existing activation path; resident callers may opt in per operation.
    enum class MoeActivationPrecision { Preserve, AllowQuantized };
}
