#ifndef FASTQ4_PARALLEL_MODEL_H
#define FASTQ4_PARALLEL_MODEL_H
namespace q4core { namespace parallel {
// Optional capability implemented by model adapters. Configuration is immutable
// after weights have been partitioned or requests have been admitted.
class AttentionParallelModel {
public:
    virtual ~AttentionParallelModel() = default;
    virtual void ConfigureAttentionParallel(int attentionDP) = 0;
    virtual const char *AttentionParallelMediaError() const { return nullptr; }
};
}}
#endif
