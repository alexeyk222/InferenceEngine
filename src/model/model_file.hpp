#pragma once

#include "src/core/stream.hpp"
#include "src/core/idictionary.hpp"
#include "src/core/status.hpp"
#include "src/model/model_format.hpp"
#include <memory>
#include <string>
#include <vector>

namespace model {

class ModelFile {
public:
    explicit ModelFile(std::unique_ptr<core::IByteStream> stream);
    
    core::Status Load();
    core::Expected<TensorMeta> GetTensorInfo(const std::string& name) const;
    std::vector<std::string> GetTensorNames() const;
    const FileHeader& GetHeader() const { return header_; }
    
    // Access to raw data stream
    core::IByteStream& GetStream() { return *stream_; }

private:
    std::unique_ptr<core::IByteStream> stream_;
    std::unique_ptr<core::IDictionary<std::string, TensorMeta>> index_;
    FileHeader header_;
    
    core::Status ParseHeader();
    core::Status ParseCatalog();
};

} // namespace model
