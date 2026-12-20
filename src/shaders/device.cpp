#include <hne/shaders/device.hpp>

#include <slang-rhi/shader-cursor.h>

#if defined(__APPLE__)
#include <CoreFoundation/CoreFoundation.h>
#include <objc/message.h>
#include <objc/runtime.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace hne::shaders {

namespace {

void check(rhi::Result result, const std::string& what) {
    if (SLANG_FAILED(result)) {
        std::ostringstream msg;
        msg << "hne_shaders: " << what << " failed (" << result << ")";
        throw std::runtime_error(msg.str());
    }
}

std::string diagnostics(slang::IBlob* blob) {
    return blob ? std::string(static_cast<const char*>(blob->getBufferPointer()), blob->getBufferSize()) : "";
}

// Prints the errors and warnings of slang-rhi, which otherwise go unreported.
class DebugCallback : public rhi::IDebugCallback {
public:
    SLANG_NO_THROW void SLANG_MCALL handleMessage(rhi::DebugMessageType type, rhi::DebugMessageSource,
                                                  const char* message) override {
        if (type == rhi::DebugMessageType::Error) {
            std::fprintf(stderr, "slang-rhi error: %s\n", message);
        }
    }
};

DebugCallback g_debug_callback;

rhi::DeviceType device_type(Backend backend) {
    switch (backend) {
    case Backend::Metal:
        return rhi::DeviceType::Metal;
    case Backend::Vulkan:
        return rhi::DeviceType::Vulkan;
    case Backend::CUDA:
        return rhi::DeviceType::CUDA;
    }
    return rhi::DeviceType::Default;
}

const rhi::BufferUsage kUsage = rhi::BufferUsage::ShaderResource | rhi::BufferUsage::UnorderedAccess |
                                    rhi::BufferUsage::CopySource | rhi::BufferUsage::CopyDestination;

}  // namespace

Backend backend_from_string(const std::string& name) {
    if (name == "metal") return Backend::Metal;
    if (name == "vulkan") return Backend::Vulkan;
    if (name == "cuda") return Backend::CUDA;
    throw std::invalid_argument("unknown backend '" + name + "', expected metal, vulkan or cuda");
}

std::string to_string(Backend backend) {
    switch (backend) {
    case Backend::Metal:
        return "metal";
    case Backend::Vulkan:
        return "vulkan";
    case Backend::CUDA:
        return "cuda";
    }
    return "unknown";
}

Backend default_backend() {
#ifdef __APPLE__
    return Backend::Metal;
#else
    return Backend::Vulkan;
#endif
}

// ── Encoder ─────────────────────────────────────────────────────────────────

void Encoder::copy(const Buffer& dst, size_t dst_offset, const Buffer& src, size_t src_offset, size_t count) {
    encoder_->copyBuffer(dst.get(), dst_offset * 4, src.get(), src_offset * 4, count * 4);
}

void Encoder::upload(const Buffer& dst, size_t offset, std::span<const float> data) {
    check(encoder_->uploadBufferData(dst.get(), offset * 4, data.size_bytes(), const_cast<float*>(data.data())),
          "uploadBufferData");
}

void Encoder::upload(const Buffer& dst, size_t offset, std::span<const int32_t> data) {
    check(encoder_->uploadBufferData(dst.get(), offset * 4, data.size_bytes(), const_cast<int32_t*>(data.data())),
          "uploadBufferData");
}

// ── Kernel ──────────────────────────────────────────────────────────────────

const Kernel::Param& Kernel::param(rhi::IShaderObject* root, const char* name) const {
    auto it = params_->find(std::string_view(name));
    if (it != params_->end()) {
        return it->second;
    }
    rhi::ShaderCursor field = rhi::ShaderCursor(root)[name];
    if (!field.isValid()) {
        throw std::runtime_error("hne_shaders: kernel " + name_ + " has no parameter '" + name + "'");
    }
    Param p;
    // The cursor falls back from the globals to the entry point, and then points into the entry point object.
    p.entry_point = field.m_baseObject != root;
    p.offset = field.m_offset;
    p.scalar = field.getTypeLayout()->getType()->getScalarType();
    return params_->emplace(name, p).first->second;
}

void Kernel::bind(rhi::IShaderObject* root, std::initializer_list<Arg> args) const {
    rhi::ComPtr<rhi::IShaderObject> entry;
    for (const Arg& arg : args) {
        const Param& p = param(root, arg.name);
        rhi::IShaderObject* object = root;
        if (p.entry_point) {
            if (!entry) {
                check(root->getEntryPoint(0, entry.writeRef()), "getEntryPoint");
            }
            object = entry.get();
        }
        rhi::Result result = SLANG_OK;
        if (arg.kind == Arg::Kind::Buffer) {
            result = object->setBinding(p.offset, rhi::Binding(arg.buffer->get()));
        } else {
            double value = arg.kind == Arg::Kind::Int ? static_cast<double>(arg.i) : arg.f;
            switch (p.scalar) {
            case slang::TypeReflection::ScalarType::Float32: {
                float v = static_cast<float>(value);
                result = object->setData(p.offset, &v, sizeof(v));
                break;
            }
            case slang::TypeReflection::ScalarType::Int32: {
                int32_t v = arg.kind == Arg::Kind::Int ? static_cast<int32_t>(arg.i) : static_cast<int32_t>(value);
                result = object->setData(p.offset, &v, sizeof(v));
                break;
            }
            case slang::TypeReflection::ScalarType::UInt32: {
                uint32_t v = arg.kind == Arg::Kind::Int ? static_cast<uint32_t>(arg.i) : static_cast<uint32_t>(value);
                result = object->setData(p.offset, &v, sizeof(v));
                break;
            }
            case slang::TypeReflection::ScalarType::Bool: {
                uint32_t v = value != 0.0 ? 1u : 0u;
                result = object->setData(p.offset, &v, sizeof(v));
                break;
            }
            default:
                throw std::runtime_error("hne_shaders: kernel " + name_ + " parameter '" + arg.name +
                                         "' is not a 32-bit scalar");
            }
        }
        if (SLANG_FAILED(result)) {
            check(result, "kernel " + name_ + " binding " + arg.name);
        }
    }
}

void Kernel::dispatch(Encoder& enc, std::array<uint32_t, 3> threads, std::initializer_list<Arg> args) const {
    std::array<uint32_t, 3> groups{};
    for (int i = 0; i < 3; ++i) {
        groups[i] = (threads[i] + group_[i] - 1) / group_[i];
    }
    dispatch_groups(enc, groups, args);
}

void Kernel::dispatch_groups(Encoder& enc, std::array<uint32_t, 3> groups, std::initializer_list<Arg> args) const {
    if (groups[0] == 0 || groups[1] == 0 || groups[2] == 0) {
        return;
    }
    rhi::IComputePassEncoder* pass = enc.get()->beginComputePass();
    rhi::IShaderObject* root = pass->bindPipeline(pipeline_);
    bind(root, args);
    pass->dispatchCompute(groups[0], groups[1], groups[2]);
    pass->end();
}

// ── Device ──────────────────────────────────────────────────────────────────

Device::Device(Backend backend, std::vector<std::string> search_paths) : backend_(backend) {
    search_paths_.push_back(HNE_SHADER_DIR);
    for (auto& path : search_paths) {
        search_paths_.push_back(std::move(path));
    }
    std::vector<const char*> paths;
    for (const auto& path : search_paths_) {
        paths.push_back(path.c_str());
    }

    // The options that SlangPy 0.43.1 sets for its sessions, with which the kernels were checked: loop inversion,
    // and warnings about unused or implicitly converted values left out.
    std::vector<slang::CompilerOptionEntry> options;
    auto add_int = [&](slang::CompilerOptionName name, int value) {
        slang::CompilerOptionEntry e{};
        e.name = name;
        e.value.kind = slang::CompilerOptionValueKind::Int;
        e.value.intValue0 = value;
        options.push_back(e);
    };
    auto add_str = [&](slang::CompilerOptionName name, const char* value) {
        slang::CompilerOptionEntry e{};
        e.name = name;
        e.value.kind = slang::CompilerOptionValueKind::String;
        e.value.stringValue0 = value;
        options.push_back(e);
    };
    add_int(slang::CompilerOptionName::LoopInversion, 1);
    add_int(slang::CompilerOptionName::GLSLForceScalarLayout, 1);
    for (const char* w : {"30856", "41012", "31010", "30051", "31106", "31107"}) {
        add_str(slang::CompilerOptionName::DisableWarning, w);
    }

    rhi::DeviceDesc desc;
    desc.deviceType = device_type(backend);
    desc.debugCallback = &g_debug_callback;
    desc.slang.searchPaths = paths.data();
    desc.slang.searchPathCount = static_cast<uint32_t>(paths.size());
    desc.slang.compilerOptionEntries = options.data();
    desc.slang.compilerOptionEntryCount = static_cast<uint32_t>(options.size());
    desc.slang.defaultMatrixLayoutMode = SLANG_MATRIX_LAYOUT_ROW_MAJOR;
    if (backend == Backend::Vulkan) {
        desc.slang.targetProfile = "spirv_1_6";
    }
    check(rhi::getRHI()->createDevice(desc, device_.writeRef()), "creating a " + to_string(backend) + " device");
    check(device_->getQueue(rhi::QueueType::Graphics, queue_.writeRef()), "getQueue");
    rhi::FenceDesc fence_desc;
    fence_desc.initialValue = 0;
    check(device_->createFence(fence_desc, fence_.writeRef()), "createFence");
    check(device_->getSlangSession(session_.writeRef()), "getSlangSession");
}

Device::~Device() {
    if (queue_) {
        queue_->waitOnHost();
    }
#if defined(__APPLE__)
    for (auto& [id, t] : timed_) {
        if (t.command_buffer) CFRelease(t.command_buffer);
    }
#endif
}

std::string Device::adapter_name() const {
    const char* name = device_->getInfo().adapterName;
    return name ? name : "";
}

Kernel Device::link(slang::IModule* module, const std::string& key, const std::string& entry) {
    rhi::ComPtr<slang::IBlob> diag;
    rhi::ComPtr<slang::IEntryPoint> ep;
    if (SLANG_FAILED(module->findEntryPointByName(entry.c_str(), ep.writeRef()))) {
        throw std::runtime_error("hne_shaders: no entry point " + entry + " in " + key);
    }
    slang::IComponentType* parts[] = {module, ep.get()};
    rhi::ComPtr<slang::IComponentType> composed, linked;
    if (SLANG_FAILED(session_->createCompositeComponentType(parts, 2, composed.writeRef(), diag.writeRef())) ||
        SLANG_FAILED(composed->link(linked.writeRef(), diag.writeRef()))) {
        throw std::runtime_error("hne_shaders: linking " + key + ":" + entry + "\n" + diagnostics(diag));
    }
    rhi::ShaderProgramDesc program_desc;
    program_desc.slangGlobalScope = linked.get();
    rhi::ComPtr<rhi::IShaderProgram> program;
    if (SLANG_FAILED(device_->createShaderProgram(program_desc, program.writeRef(), diag.writeRef()))) {
        throw std::runtime_error("hne_shaders: compiling " + key + ":" + entry + "\n" + diagnostics(diag));
    }
    rhi::ComputePipelineDesc pipeline_desc;
    pipeline_desc.program = program.get();
    Kernel k;
    k.name_ = key + ":" + entry;
    check(device_->createComputePipeline(pipeline_desc, k.pipeline_.writeRef()), "creating pipeline " + k.name_);
    SlangUInt sizes[3] = {1, 1, 1};
    linked->getLayout()->getEntryPointByIndex(0)->getComputeThreadGroupSize(3, sizes);
    for (int i = 0; i < 3; ++i) {
        k.group_[i] = static_cast<uint32_t>(std::max<SlangUInt>(sizes[i], 1));
    }
    return k;
}

Kernel Device::kernel(const std::string& module, const std::string& entry) {
    std::string name = module;
    if (name.size() > 6 && name.ends_with(".slang")) {
        name.resize(name.size() - 6);
    }
    std::string key = name + ":" + entry;
    if (auto it = kernels_.find(key); it != kernels_.end()) {
        return it->second;
    }
    rhi::ComPtr<slang::IBlob> diag;
    slang::IModule* mod = session_->loadModule(name.c_str(), diag.writeRef());
    if (!mod) {
        throw std::runtime_error("hne_shaders: loading module " + name + "\n" + diagnostics(diag));
    }
    Kernel k = link(mod, name, entry);
    kernels_[key] = k;
    return k;
}

Kernel Device::kernel_from_source(const std::string& module, const std::string& source, const std::string& entry) {
    std::string key = module + ":" + entry;
    if (auto it = kernels_.find(key); it != kernels_.end()) {
        return it->second;
    }
    rhi::ComPtr<slang::IBlob> diag;
    std::string path = module + ".slang";
    slang::IModule* mod =
        session_->loadModuleFromSourceString(module.c_str(), path.c_str(), source.c_str(), diag.writeRef());
    if (!mod) {
        throw std::runtime_error("hne_shaders: compiling generated module " + module + "\n" + diagnostics(diag));
    }
    Kernel k = link(mod, module, entry);
    kernels_[key] = k;
    return k;
}

std::string Device::read_source(const std::string& file) const {
    for (const auto& dir : search_paths_) {
        std::filesystem::path path = std::filesystem::path(dir) / file;
        std::ifstream in(path, std::ios::binary);
        if (in) {
            std::ostringstream text;
            text << in.rdbuf();
            return text.str();
        }
    }
    throw std::runtime_error("hne_shaders: " + file + " is not in the shader search paths");
}

Buffer Device::buffer(size_t count) {
    std::vector<float> zeros(std::max<size_t>(count, 1), 0.0f);
    return buffer(std::span<const float>(zeros));
}

Buffer Device::buffer(std::span<const float> data) {
    rhi::BufferDesc desc;
    desc.size = std::max<size_t>(data.size(), 1) * 4;
    desc.elementSize = 4;
    desc.usage = kUsage;
    desc.defaultState = rhi::ResourceState::UnorderedAccess;
    desc.memoryType = rhi::MemoryType::DeviceLocal;
    Buffer b;
    float zero = 0.0f;
    check(device_->createBuffer(desc, data.empty() ? &zero : data.data(), b.buffer_.writeRef()), "createBuffer");
    b.count_ = data.size();
    return b;
}

Buffer Device::buffer(std::span<const int32_t> data) {
    std::vector<float> bits(data.size());
    if (!data.empty()) {
        std::memcpy(bits.data(), data.data(), data.size_bytes());
    }
    return buffer(std::span<const float>(bits));
}

void Device::upload(const Buffer& dst, std::span<const float> data, size_t offset) {
    Encoder enc = encoder();
    enc.upload(dst, offset, data);
    submit(enc);
}

void Device::upload(const Buffer& dst, std::span<const int32_t> data, size_t offset) {
    Encoder enc = encoder();
    enc.upload(dst, offset, data);
    submit(enc);
}

std::vector<float> Device::read(const Buffer& src, size_t count, size_t offset) {
    count = std::min(count, src.size() - offset);
    std::vector<float> out(count);
    wait();
    if (count) {
        check(device_->readBuffer(src.get(), offset * 4, count * 4, out.data()), "readBuffer");
    }
    return out;
}

std::vector<int32_t> Device::read_int(const Buffer& src, size_t count, size_t offset) {
    count = std::min(count, src.size() - offset);
    std::vector<int32_t> out(count);
    wait();
    if (count) {
        check(device_->readBuffer(src.get(), offset * 4, count * 4, out.data()), "readBuffer");
    }
    return out;
}

Encoder Device::encoder() {
    Encoder enc;
    check(queue_->createCommandEncoder(enc.encoder_.writeRef()), "createCommandEncoder");
    return enc;
}

uint64_t Device::submit(Encoder& enc) {
    if (enc.slot_ >= 0) {
        enc.encoder_->writeTimestamp(timestamps_.get(), static_cast<uint32_t>(2 * enc.slot_ + 1));
    }
    rhi::ComPtr<rhi::ICommandBuffer> cmd;
    check(enc.encoder_->finish(cmd.writeRef()), "finishing a command buffer");
    uint64_t id = ++submitted_;
    if (enc.timed_) {
        Timed t{enc.slot_, nullptr};
#if defined(__APPLE__)
        // The command queue recycles the rhi command buffer once the GPU is done, which makes it hand out a new
        // MTLCommandBuffer, so the timer retains the one that this submission commits.
        rhi::NativeHandle handle;
        if (backend_ == Backend::Metal && SLANG_SUCCEEDED(cmd->getNativeHandle(&handle)) && handle.value) {
            t.command_buffer = reinterpret_cast<void*>(handle.value);
            CFRetain(t.command_buffer);
        }
#endif
        timed_[id] = t;
    }
    rhi::ICommandBuffer* cmds[] = {cmd.get()};
    rhi::IFence* fences[] = {fence_.get()};
    rhi::SubmitDesc desc;
    desc.commandBuffers = cmds;
    desc.commandBufferCount = 1;
    desc.signalFences = fences;
    desc.signalFenceValues = &id;
    desc.signalFenceCount = 1;
    check(queue_->submit(desc), "submit");
    enc.encoder_ = nullptr;
    return id;
}

uint64_t Device::run(const std::function<void(Encoder&)>& fn) {
    Encoder enc = encoder();
    fn(enc);
    return submit(enc);
}

void Device::wait(uint64_t id) {
    rhi::IFence* fences[] = {fence_.get()};
    check(device_->waitForFences(1, fences, &id, true, std::numeric_limits<uint64_t>::max()), "waitForFences");
}

void Device::wait() {
    check(queue_->waitOnHost(), "waitOnHost");
}

Encoder Device::timed_encoder() {
    constexpr uint32_t kSlots = 256;
    Encoder enc = encoder();
    enc.timed_ = true;
    if (backend_ != Backend::Metal) {
        if (!timestamps_tried_) {
            timestamps_tried_ = true;
            rhi::QueryPoolDesc desc;
            desc.type = rhi::QueryType::Timestamp;
            desc.count = 2 * kSlots;
            uint64_t frequency = device_->getInfo().timestampFrequency;
            if (frequency == 0 || SLANG_FAILED(device_->createQueryPool(desc, timestamps_.writeRef()))) {
                timestamps_ = nullptr;
            } else {
                ms_per_tick_ = 1000.0 / static_cast<double>(frequency);
            }
        }
        if (timestamps_) {
            enc.slot_ = next_slot_;
            next_slot_ = (next_slot_ + 1) % kSlots;
            enc.encoder_->writeTimestamp(timestamps_.get(), static_cast<uint32_t>(2 * enc.slot_));
        }
    }
    return enc;
}

double Device::gpu_ms(uint64_t id) {
    auto it = timed_.find(id);
    if (it == timed_.end()) return -1.0;
    Timed t = it->second;
    timed_.erase(it);
    wait(id);
#if defined(__APPLE__)
    if (t.command_buffer) {
        // The fence can signal before the command buffer is marked complete, and until then its GPU start and end
        // times read as zero, which gave steps of 0 ms and, with the start alone missing, of days.
        reinterpret_cast<void (*)(void*, SEL)>(objc_msgSend)(t.command_buffer, sel_registerName("waitUntilCompleted"));
        auto seconds = reinterpret_cast<double (*)(void*, SEL)>(objc_msgSend);
        double start = seconds(t.command_buffer, sel_registerName("GPUStartTime"));
        double end = seconds(t.command_buffer, sel_registerName("GPUEndTime"));
        CFRelease(t.command_buffer);
        return (end - start) * 1000.0;
    }
#endif
    if (t.slot >= 0) {
        uint64_t ticks[2] = {0, 0};
        if (SLANG_SUCCEEDED(timestamps_->getResult(static_cast<uint32_t>(2 * t.slot), 2, ticks))) {
            return static_cast<double>(ticks[1] - ticks[0]) * ms_per_tick_;
        }
    }
    return -1.0;
}

}  // namespace hne::shaders
