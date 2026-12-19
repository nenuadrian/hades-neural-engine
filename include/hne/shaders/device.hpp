#pragma once

#include <array>
#include <concepts>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <slang-rhi.h>

namespace hne::shaders {

// The graphics APIs that run the kernels. Metal reaches Apple GPUs, Vulkan reaches Apple GPUs through MoltenVK
// as well as NVIDIA, AMD and Intel GPUs, and CUDA reaches NVIDIA GPUs through NVRTC.
enum class Backend { Metal, Vulkan, CUDA };

// The backend named "metal", "vulkan" or "cuda", throwing std::invalid_argument for other names.
Backend backend_from_string(const std::string& name);
std::string to_string(Backend backend);
// The backend a machine is most likely to have, Metal on macOS and Vulkan elsewhere.
Backend default_backend();

class Device;

// A GPU buffer of 4-byte elements, which kernels read as RWStructuredBuffer<float> or RWStructuredBuffer<int>.
// Copies share the same GPU memory.
class Buffer {
public:
    Buffer() = default;
    [[nodiscard]] size_t size() const { return count_; }
    [[nodiscard]] rhi::IBuffer* get() const { return buffer_.get(); }
    explicit operator bool() const { return buffer_ != nullptr; }

private:
    friend class Device;
    rhi::ComPtr<rhi::IBuffer> buffer_;
    size_t count_ = 0;
};

// A kernel argument, bound to the parameter of the entry point, or the global of its module, with the same name.
// Numbers are converted to the scalar type that reflection reports for the parameter, which keeps an integer
// passed for a float parameter (or the reverse) from arriving as the wrong bits.
struct Arg {
    enum class Kind { Buffer, Int, Float };

    Arg(const char* n, const Buffer& b) : name(n), kind(Kind::Buffer), buffer(&b) {}
    template <std::integral T>
    Arg(const char* n, T v) : name(n), kind(Kind::Int), i(static_cast<int64_t>(v)) {}
    template <std::floating_point T>
    Arg(const char* n, T v) : name(n), kind(Kind::Float), f(static_cast<double>(v)) {}

    const char* name;
    Kind kind;
    const Buffer* buffer = nullptr;
    int64_t i = 0;
    double f = 0.0;
};

// Records GPU work for one submission: kernel dispatches, buffer copies and uploads, in order.
class Encoder {
public:
    [[nodiscard]] rhi::ICommandEncoder* get() const { return encoder_.get(); }
    // Copies `count` elements from src at element src_offset to dst at element dst_offset.
    void copy(const Buffer& dst, size_t dst_offset, const Buffer& src, size_t src_offset, size_t count);
    // Writes `data` into dst from element `offset`, at the point of the command stream where it is recorded.
    void upload(const Buffer& dst, size_t offset, std::span<const float> data);
    void upload(const Buffer& dst, size_t offset, std::span<const int32_t> data);

private:
    friend class Device;
    rhi::ComPtr<rhi::ICommandEncoder> encoder_;
    bool timed_ = false;
    int64_t slot_ = -1;  // the pair of timestamps of a timed encoder on Vulkan and CUDA
};

// A compute entry point compiled for one device. A dispatch covers at least the requested number of threads in
// whole thread groups, and the kernel checks its own bounds, as with SlangPy's ComputeKernel.dispatch.
class Kernel {
public:
    Kernel() = default;
    void dispatch(Encoder& enc, std::array<uint32_t, 3> threads, std::initializer_list<Arg> args) const;
    void dispatch(Encoder& enc, uint32_t threads, std::initializer_list<Arg> args) const {
        dispatch(enc, {threads, 1, 1}, args);
    }
    // Dispatches whole thread groups, for kernels that index their work by group.
    void dispatch_groups(Encoder& enc, std::array<uint32_t, 3> groups, std::initializer_list<Arg> args) const;
    [[nodiscard]] std::array<uint32_t, 3> group_size() const { return group_; }
    [[nodiscard]] const std::string& name() const { return name_; }
    explicit operator bool() const { return pipeline_ != nullptr; }

private:
    friend class Device;
    // Where a parameter lives, found once through the reflection of the program and reused by later dispatches,
    // which keeps the cost of binding an argument to a hash lookup.
    struct Param {
        bool entry_point = false;  // a parameter of the entry point, not a global
        rhi::ShaderOffset offset;
        slang::TypeReflection::ScalarType scalar = slang::TypeReflection::ScalarType::None;
    };
    struct NameHash {
        using is_transparent = void;
        size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
    };
    using ParamCache = std::unordered_map<std::string, Param, NameHash, std::equal_to<>>;
    void bind(rhi::IShaderObject* root, std::initializer_list<Arg> args) const;
    const Param& param(rhi::IShaderObject* root, const char* name) const;
    rhi::ComPtr<rhi::IComputePipeline> pipeline_;
    std::array<uint32_t, 3> group_{1, 1, 1};
    std::string name_;
    std::shared_ptr<ParamCache> params_ = std::make_shared<ParamCache>();  // shared by copies of the kernel
};

// One GPU and the Slang compiler session that builds kernels for it. Modules are found by name in the search paths,
// which start with HNE_SHADER_DIR (the kernels of hne_shaders) and continue with the paths given here.
class Device {
public:
    explicit Device(Backend backend, std::vector<std::string> search_paths = {});
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    [[nodiscard]] Backend backend() const { return backend_; }
    [[nodiscard]] std::string adapter_name() const;
    [[nodiscard]] rhi::IDevice* get() const { return device_.get(); }

    // The entry point `entry` of the module `module` ("gpt2" or "gpt2.slang" finds gpt2.slang in the search
    // paths), compiled once and cached.
    Kernel kernel(const std::string& module, const std::string& entry);
    // The entry point `entry` of a module compiled from source text, cached under `module`. Templated kernels
    // such as the matrix products are generated this way.
    Kernel kernel_from_source(const std::string& module, const std::string& source, const std::string& entry);
    // The text of a file in the search paths, for templates such as matmul.slang.in.
    std::string read_source(const std::string& file) const;

    // Buffers of `count` elements set to zero, or holding `data`.
    Buffer buffer(size_t count);
    Buffer buffer(std::span<const float> data);
    Buffer buffer(std::span<const int32_t> data);

    // Uploads in their own submission, ordered after the work submitted before them.
    void upload(const Buffer& dst, std::span<const float> data, size_t offset = 0);
    void upload(const Buffer& dst, std::span<const int32_t> data, size_t offset = 0);
    // Waits for the work submitted so far and reads `count` elements from `offset` (all of the buffer by default).
    std::vector<float> read(const Buffer& src, size_t count = SIZE_MAX, size_t offset = 0);
    std::vector<int32_t> read_int(const Buffer& src, size_t count = SIZE_MAX, size_t offset = 0);

    Encoder encoder();
    // Submits the encoder's work and returns an id that wait() accepts.
    uint64_t submit(Encoder& enc);
    // Records the work of `fn` into one encoder and submits it.
    uint64_t run(const std::function<void(Encoder&)>& fn);
    // Waits for one submission, or for all submitted work.
    void wait(uint64_t id);
    void wait();

    // An encoder whose GPU time gpu_ms() reports once its submission has finished. On Vulkan and CUDA the time runs
    // between timestamps written at the start and the end of the encoder, and on Metal, where slang-rhi writes
    // timestamps but cannot read them back, between the GPU start and end times of the command buffer.
    Encoder timed_encoder();
    // The GPU time in milliseconds of a submission from timed_encoder(), after waiting for it, and -1 when the
    // backend reports neither kind of time. A submission can be asked once.
    double gpu_ms(uint64_t id);

private:
    Kernel link(slang::IModule* module, const std::string& key, const std::string& entry);

    Backend backend_;
    std::vector<std::string> search_paths_;
    rhi::ComPtr<rhi::IDevice> device_;
    rhi::ComPtr<rhi::ICommandQueue> queue_;
    rhi::ComPtr<rhi::IFence> fence_;
    rhi::ComPtr<slang::ISession> session_;
    uint64_t submitted_ = 0;
    std::unordered_map<std::string, Kernel> kernels_;
    struct Timed {
        int64_t slot;
        void* command_buffer;  // a retained MTLCommandBuffer on Metal
    };
    rhi::ComPtr<rhi::IQueryPool> timestamps_;
    bool timestamps_tried_ = false;
    double ms_per_tick_ = 0.0;
    uint32_t next_slot_ = 0;
    std::unordered_map<uint64_t, Timed> timed_;
};

}  // namespace hne::shaders
