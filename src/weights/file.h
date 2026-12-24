#pragma once
#include <fastllm_runtime/file.h>

namespace fastq4::io {
using flrt::io::openRead;
using flrt::io::closeRead;
using flrt::io::fileBytes;
using flrt::io::readAt;
using flrt::io::readExact;
using flrt::io::mappingAlignment;
using flrt::io::mapReadOnly;
using flrt::io::unmap;
}
