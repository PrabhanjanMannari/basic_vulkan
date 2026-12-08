#include <iostream>
#include <stdexcept>
#include <cassert>
#include <array>
#include <vector>
#include <string_view>
#include <string>
#include <sstream>
#include <fstream>
#include <utility>
#include <chrono>

#include <vulkan/vulkan.h>
#include <vulkan/vulkan_core.h>
#define VMA_IMPLEMENTATION
#include <vma/vk_mem_alloc.h>

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <tiny_obj_loader.h>

constexpr int WIN_WIDTH{1280};
constexpr int WIN_HEIGHT{768};

#define NDEBUG 
constexpr void chk(VkResult result) {
#ifdef NDEBUG 
    assert(result == VK_SUCCESS);
#endif 
}

class VulkanApp {
public:
    GLFWwindow *m_win{nullptr};

    VkInstance m_instance{VK_NULL_HANDLE};

    VkSurfaceKHR m_surface{VK_NULL_HANDLE};
    VkSurfaceCapabilitiesKHR m_surfaceCaps{};

    VkPhysicalDevice m_physicalDevice{VK_NULL_HANDLE};
    uint32_t m_queueFamilyIdx{0};

    VkDevice m_device{VK_NULL_HANDLE};
    VkQueue m_deviceQueue{VK_NULL_HANDLE};

    struct Swapchain {
        VkSwapchainKHR handle{VK_NULL_HANDLE};
        VkExtent2D extent{};
        VkFormat format{};
        std::vector<VkImage> images{};
        std::vector<VkImageView> imageViews{};
    };
    Swapchain m_swapchain{};

    VmaAllocator m_vmaAllocator{VK_NULL_HANDLE};

    struct Image {
        VkImage handle{VK_NULL_HANDLE};
        VmaAllocation allocation{VK_NULL_HANDLE};
        VkFormat format{VK_FORMAT_D32_SFLOAT_S8_UINT};
        VkImageView view{VK_NULL_HANDLE};

        void reset(VkDevice device, VmaAllocator allocator) {
            vkDestroyImageView(device, view, nullptr);
            vmaDestroyImage(allocator, handle, allocation);
        }
    };

    Image m_depthImage{};

    VkDescriptorSetLayout m_descriptorSetLayout{VK_NULL_HANDLE};
    VkPipelineLayout m_graphicsPipelineLayout{VK_NULL_HANDLE};
    VkPipeline m_graphicsPipeline{VK_NULL_HANDLE};

    struct AllocatedBuffer {
        VkDevice associatedDevice{VK_NULL_HANDLE};
        VkDeviceMemory memory{VK_NULL_HANDLE};
        VkBuffer handle{VK_NULL_HANDLE};
        void *mappedData{nullptr};

        AllocatedBuffer(VkDevice associatedDevice)
            : associatedDevice{associatedDevice}, memory{VK_NULL_HANDLE}, handle{VK_NULL_HANDLE}, mappedData{nullptr} {}

        ~AllocatedBuffer(void) {
           reset(); 
        }

        AllocatedBuffer(const AllocatedBuffer &buffer) = delete;
        AllocatedBuffer& operator=(const AllocatedBuffer &buffer) = delete;

        AllocatedBuffer(AllocatedBuffer &&buffer) noexcept {
            associatedDevice = std::exchange(buffer.associatedDevice, VK_NULL_HANDLE);
            memory = std::exchange(buffer.memory, VK_NULL_HANDLE);
            handle = std::exchange(buffer.handle, VK_NULL_HANDLE); 
            mappedData = std::exchange(buffer.mappedData, nullptr);
        }
        AllocatedBuffer& operator=(AllocatedBuffer &&buffer) {
            reset();
            associatedDevice = std::exchange(buffer.associatedDevice, VK_NULL_HANDLE);
            memory = std::exchange(buffer.memory, VK_NULL_HANDLE);
            handle = std::exchange(buffer.handle, VK_NULL_HANDLE); 
            mappedData = std::exchange(buffer.mappedData, nullptr);
            return *this;
        }

        void reset() {
            if (mappedData != nullptr) {
                vkUnmapMemory(associatedDevice, memory);
            }
            if (memory != VK_NULL_HANDLE && handle != VK_NULL_HANDLE) {
                vkFreeMemory(associatedDevice, memory, nullptr);
                vkDestroyBuffer(associatedDevice, handle, nullptr);
            }
            mappedData = nullptr;
            handle = VK_NULL_HANDLE;
            memory = VK_NULL_HANDLE;
            associatedDevice = VK_NULL_HANDLE;
        }
    };

    AllocatedBuffer m_vertexBuffer{VK_NULL_HANDLE};
    AllocatedBuffer m_indexBuffer{VK_NULL_HANDLE};
    AllocatedBuffer m_uniformBuffer{VK_NULL_HANDLE};

    VkDescriptorPool m_descriptorPool{VK_NULL_HANDLE};
    VkDescriptorSet m_descriptorSet{VK_NULL_HANDLE};

    VkCommandPool m_commandPool{VK_NULL_HANDLE};
    VkCommandBuffer m_commandBuffer{VK_NULL_HANDLE};

    VkFence m_drawFence{VK_NULL_HANDLE};
    VkSemaphore m_acquireSemaphore{VK_NULL_HANDLE};
    std::vector<VkSemaphore> m_renderFinishedSemaphoreList{};

    inline static constexpr std::array<char const*, 1> m_reqdDevExtensions {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
    };

    struct UniformBufferObject {
        alignas(16) glm::mat4 model{};
        alignas(16) glm::mat4 view{};
        alignas(16) glm::mat4 proj{};
    };

    struct Vertex {
        glm::vec3 pos{};
        glm::vec3 color{};
        static VkVertexInputBindingDescription getBindingDescription(void) {
            VkVertexInputBindingDescription desc {
                .binding = 0,
                .stride  = sizeof(Vertex),
                .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
            };
            return desc;
        }
        static std::array<VkVertexInputAttributeDescription, 2> getAttributeDescription(void) {
            std::array<VkVertexInputAttributeDescription, 2> desc {
                VkVertexInputAttributeDescription{.location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, pos)},
                VkVertexInputAttributeDescription{.location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, color)},
            };
            return desc;
        }
    };

    /*const std::vector<Vertex> m_vertices {
        {{-0.5f,-0.5f, 0.0f}, {1.0f, 0.0f, 0.0f}},
        {{ 0.5f,-0.5f, 0.0f}, {0.0f, 1.0f, 1.0f}},
        {{ 0.5f, 0.5f, 0.0f}, {0.0f, 1.0f, 0.0f}},
        {{-0.5f, 0.5f, 0.0f}, {0.0f, 0.0f, 1.0f}},
    };*/
    std::vector<Vertex> m_vertices{};

    const std::vector<uint16_t> m_indices {
        0, 1, 2, 2, 3, 0,
    };

    VulkanApp(void) {
        init();
    }

    ~VulkanApp(void) {
        cleanup();
    }

    void initWindow(void) {
        glfwInit();
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        m_win = glfwCreateWindow(WIN_WIDTH, WIN_HEIGHT, "Window", nullptr, nullptr);
        if (m_win == nullptr) {
            glfwTerminate();
            throw std::runtime_error("Unable to create GLFW window");
        }
    }

    void createInstance(void) {
        VkApplicationInfo appInfo {
            .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
            .pApplicationName = "Basic Vulkan",
            .apiVersion = VK_API_VERSION_1_4,
        };

        uint32_t instanceExtensionCount{0};
        char const* const* instanceExtensions = glfwGetRequiredInstanceExtensions(&instanceExtensionCount);
        
        constexpr uint32_t LAYER_COUNT{1};
        constexpr std::array<char const*, LAYER_COUNT> instanceLayers {
            "VK_LAYER_KHRONOS_validation",
        };

        VkInstanceCreateInfo createInfo {
            .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            .pApplicationInfo = &appInfo, 
#ifdef NDEBUG //@TODO This works only for validation layers. Should change this when other layers are enabled 
            .enabledLayerCount = instanceLayers.size(),
            .ppEnabledLayerNames = instanceLayers.data(),
#endif 
            .enabledExtensionCount = instanceExtensionCount, 
            .ppEnabledExtensionNames = instanceExtensions,
        };

        chk(vkCreateInstance(&createInfo, nullptr, &m_instance));
    }

    void createSurface(void) {
        chk(glfwCreateWindowSurface(m_instance, m_win, nullptr, &m_surface));
    }

    std::optional<uint32_t> findQueueFamilyGraphicsAndPresentationSupport(const VkPhysicalDevice &physicalDevice) {
        std::vector<VkQueueFamilyProperties2> queueFamilyProperties{};
        uint32_t queueFamilyCount{0};
        vkGetPhysicalDeviceQueueFamilyProperties2(physicalDevice, &queueFamilyCount, nullptr);
        queueFamilyProperties.resize(queueFamilyCount);

        for (auto &qProps : queueFamilyProperties) {
            qProps.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
        }
        vkGetPhysicalDeviceQueueFamilyProperties2(physicalDevice, &queueFamilyCount, queueFamilyProperties.data());

        for (uint32_t qIdx{0}; qIdx < queueFamilyCount; ++qIdx) {
            const auto &qProps{queueFamilyProperties[qIdx]};
            const auto qFlags{qProps.queueFamilyProperties.queueFlags};
            const bool doesSupportGraphics{(qFlags & VK_QUEUE_GRAPHICS_BIT) != 0};
            VkBool32 doesSupportPresentation{};
            chk(vkGetPhysicalDeviceSurfaceSupportKHR(physicalDevice, qIdx, m_surface, &doesSupportPresentation));
            const bool isQueueFamilyEligible{doesSupportGraphics && (doesSupportPresentation == VK_TRUE)};

            if (isQueueFamilyEligible) {
                return qIdx;
            }
        }
        return std::optional<size_t>{};
    }


    // @TODO Connect this with the features being enabled when creating a logical device 
    bool checkPhysicalDeviceFeatures(const VkPhysicalDevice &physicalDevice) {
        VkPhysicalDeviceVulkan11Features vk11Features {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        };
        VkPhysicalDeviceVulkan12Features vk12Features {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            .pNext = &vk11Features,
        };
        VkPhysicalDeviceVulkan13Features vk13Features {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            .pNext = &vk12Features,
        };
        VkPhysicalDeviceFeatures2 vkFeatures {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &vk13Features,
            .features = VkPhysicalDeviceFeatures{},
        };

        vkGetPhysicalDeviceFeatures2(physicalDevice, &vkFeatures);

        bool areVk10FeaturesSupported {vkFeatures.features.samplerAnisotropy == VK_TRUE};
        bool areVk11FeaturesSupported {vk11Features.shaderDrawParameters == VK_TRUE};
        bool areVk12FeaturesSupported {
            vk12Features.descriptorIndexing                        && 
            vk12Features.shaderSampledImageArrayNonUniformIndexing && 
            vk12Features.descriptorBindingVariableDescriptorCount  && 
            vk12Features.runtimeDescriptorArray                    &&
            vk12Features.bufferDeviceAddress
        };
        bool areVk13FeaturesSupported {
            vk13Features.synchronization2 && vk13Features.dynamicRendering
        };

        return areVk10FeaturesSupported && areVk11FeaturesSupported && areVk12FeaturesSupported && areVk13FeaturesSupported;
    }

    bool checkReqdExtensionSupport(const VkPhysicalDevice &physicalDevice) {
        uint32_t devExtensionCount{0};
        vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &devExtensionCount, nullptr);
        std::vector<VkExtensionProperties> devExtensionProps(devExtensionCount);
        vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &devExtensionCount, devExtensionProps.data());

        bool doesSupportReqdExtensions{true};
        for (const auto &curReqdExt : m_reqdDevExtensions) {
            bool doesSupportCurExtension{false};
            for (const auto &devExt : devExtensionProps) {
                if (std::string_view{devExt.extensionName} == std::string_view{curReqdExt}) {
                    doesSupportCurExtension = true;
                }
            }
            if (!doesSupportCurExtension) {
                doesSupportReqdExtensions = false;
                break;
            }
        }
        return doesSupportReqdExtensions;
    }

    /**
     * Check the GPUs for the following properties 
     * 1. Has a queue family with both graphics and presentation capabilities 
     * 2. Supports all the required extensions 
     * 3. Has all the required features 
     * Select the first discrete GPU that satisfies these properties. 
     * If no such discrete GPU exists, select the first GPU that satisfies these properties 
     */
    void selectPhysicalDevice(void) {
        uint32_t deviceCount{0};
        chk(vkEnumeratePhysicalDevices(m_instance, &deviceCount, nullptr));
        std::vector<VkPhysicalDevice> physicalDeviceList{};
        physicalDeviceList.resize(deviceCount);
        chk(vkEnumeratePhysicalDevices(m_instance, &deviceCount, physicalDeviceList.data()));

        bool foundDiscreteGPU{false};
        bool usingNonDiscreteGPU{false};
        uint32_t nonDiscreteDevIdx{0};
        uint32_t nonDiscreteQIdx{0};

        for (uint32_t idx{0}; idx < deviceCount; ++idx) {
            const auto &physicalDevice{physicalDeviceList[idx]};

            VkPhysicalDeviceProperties2 devProps{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            vkGetPhysicalDeviceProperties2(physicalDevice, &devProps);

            const auto qIdx{findQueueFamilyGraphicsAndPresentationSupport(physicalDevice)};
            if (!qIdx.has_value()) {
                continue;
            }
            
            bool doesSupportReqdExtensions{checkReqdExtensionSupport(physicalDevice)};
            bool doesSupportReqdFeatures{checkPhysicalDeviceFeatures(physicalDevice)};
            bool isDiscreteGpu{devProps.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU};
            if (doesSupportReqdExtensions && doesSupportReqdFeatures) {
                if (isDiscreteGpu) {
                    m_physicalDevice = physicalDeviceList[idx];
                    m_queueFamilyIdx = qIdx.value();
                    std::cout << "Selecting the first satisfactory discrete GPU\n";
                    foundDiscreteGPU = true;
                    usingNonDiscreteGPU = false;
                    break; // Exiting the search once the first appropriate discrete GPU is found
                }
                else if (!usingNonDiscreteGPU) {
                    // Save the first non discrete GPU values and continue the search 
                    usingNonDiscreteGPU = true;
                    nonDiscreteDevIdx = idx;
                    nonDiscreteQIdx = qIdx.value();
                }
            }
        }

        if (usingNonDiscreteGPU) {
            m_physicalDevice = physicalDeviceList[nonDiscreteDevIdx];
            m_queueFamilyIdx = nonDiscreteQIdx;
            std::cerr << "Selecting the first satisfactory non discrete physical device\n";
        }
        else if (!foundDiscreteGPU) {
            // None of the GPUs satisfy the requirements 
            throw std::runtime_error("Unable to find any satisfactory physical device\n");
        }

        chk(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(m_physicalDevice, m_surface, &m_surfaceCaps));
    }


    void createLogicalDevice(void) {
        VkPhysicalDeviceVulkan11Features vk11Features {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            .shaderDrawParameters = true,
        };
        VkPhysicalDeviceVulkan12Features vk12Features {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            .pNext = &vk11Features,
            .descriptorIndexing                         = true, 
            .shaderSampledImageArrayNonUniformIndexing  = true, 
            .descriptorBindingVariableDescriptorCount   = true, 
            .runtimeDescriptorArray                     = true,
            .bufferDeviceAddress                        = true,
        };

        VkPhysicalDeviceVulkan13Features vk13Features {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            .pNext = &vk12Features,
            .synchronization2 = true, 
            .dynamicRendering = true,
        };

        VkPhysicalDeviceFeatures vk10Features{
            .samplerAnisotropy = VK_TRUE
        };

        const float qPriorities{1.0f};
        VkDeviceQueueCreateInfo queueCreateInfo {
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = m_queueFamilyIdx,
            .queueCount = 1,
            .pQueuePriorities = &qPriorities,
        };

        VkDeviceCreateInfo createInfo {
            .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .pNext = &vk13Features,
            .queueCreateInfoCount = 1, 
            .pQueueCreateInfos = &queueCreateInfo,
            .enabledExtensionCount = static_cast<uint32_t>(m_reqdDevExtensions.size()),
            .ppEnabledExtensionNames = m_reqdDevExtensions.data(),
            .pEnabledFeatures = &vk10Features,
        };

        chk(vkCreateDevice(m_physicalDevice, &createInfo, nullptr, &m_device));
        vkGetDeviceQueue(m_device, m_queueFamilyIdx, 0, &m_deviceQueue);
    }

    void setupVma(void) {
        VmaVulkanFunctions vkFunctions {
            .vkGetInstanceProcAddr = vkGetInstanceProcAddr,
            .vkGetDeviceProcAddr   = vkGetDeviceProcAddr, 
            .vkCreateImage         = vkCreateImage,
        };
        VmaAllocatorCreateInfo allocatorCreateInfo {
            .flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT,
            .physicalDevice = m_physicalDevice, 
            .device = m_device, 
            .pVulkanFunctions = &vkFunctions, 
            .instance = m_instance, 
            .vulkanApiVersion =  VK_API_VERSION_1_4,
        };
        chk(vmaCreateAllocator(&allocatorCreateInfo, &m_vmaAllocator));
    }

    void createSwapchain(void) {
        if (m_surfaceCaps.currentExtent.width == 0xFFFFFFFF) {
            int width{}, height{};
            glfwGetWindowSize(m_win, &width, &height);
            m_swapchain.extent =  VkExtent2D {
                .width = static_cast<uint32_t>(width), 
                .height = static_cast<uint32_t>(height),
            };
        }
        else {
            m_swapchain.extent = m_surfaceCaps.currentExtent;
        }
        //@TODO Query surface capabilities, formats and present modes 
        m_swapchain.format = VkFormat{VK_FORMAT_B8G8R8A8_SRGB};
        VkSwapchainCreateInfoKHR createInfo {
            .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
            .surface = m_surface, 
            .minImageCount = m_surfaceCaps.minImageCount, 
            .imageFormat = m_swapchain.format, 
            .imageColorSpace = VK_COLORSPACE_SRGB_NONLINEAR_KHR, 
            .imageExtent = VkExtent2D{.width = m_swapchain.extent.width, .height = m_swapchain.extent.height},
            .imageArrayLayers = 1, 
            .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 
            .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR, 
            .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
            .presentMode = VK_PRESENT_MODE_FIFO_KHR,
        };
        chk(vkCreateSwapchainKHR(m_device, &createInfo, nullptr, &m_swapchain.handle));

        uint32_t imageCount{0};
        chk(vkGetSwapchainImagesKHR(m_device, m_swapchain.handle, &imageCount, nullptr));
        m_swapchain.images.resize(imageCount);
        chk(vkGetSwapchainImagesKHR(m_device, m_swapchain.handle, &imageCount, m_swapchain.images.data()));
        m_swapchain.imageViews.resize(imageCount);
        for (size_t idx{0}; idx < imageCount; ++idx) {
            const auto &image{m_swapchain.images[idx]};
            VkImageViewCreateInfo imgViewCreateInfo {
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = image,
                .viewType = VK_IMAGE_VIEW_TYPE_2D,
                .format   = m_swapchain.format,
                .components = {
                    VK_COMPONENT_SWIZZLE_IDENTITY,
                    VK_COMPONENT_SWIZZLE_IDENTITY,
                    VK_COMPONENT_SWIZZLE_IDENTITY,
                    VK_COMPONENT_SWIZZLE_IDENTITY,
                },
                .subresourceRange = {
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, 
                    .levelCount = 1,
                    .layerCount = 1,
                },
            };
            chk(vkCreateImageView(m_device, &imgViewCreateInfo, nullptr, &m_swapchain.imageViews[idx]));
        }
    }

    // @TODO Use std::byte instead?
    std::vector<char> readFile(const std::string &filename) {
        std::ifstream file{filename};
        if (!file.is_open()) {
            throw std::runtime_error("Unable to open shader file at: " + filename);
        }

        std::vector<char> shaderBytecode {
            std::istreambuf_iterator<char>{file},
            std::istreambuf_iterator<char>{}
        };
        return shaderBytecode;
    }

    void createDescriptorSetLayout(void) {
        VkDescriptorSetLayoutBinding uboLayoutBinding {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
        };
        VkDescriptorSetLayoutCreateInfo createInfo {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1, 
            .pBindings = &uboLayoutBinding,
        };
        vkCreateDescriptorSetLayout(m_device, &createInfo, nullptr, &m_descriptorSetLayout);
    }

    void createDepthImage(void) {
        VkFormatProperties2 formatProperties {
            .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
        };
        vkGetPhysicalDeviceFormatProperties2(m_physicalDevice, m_depthImage.format, &formatProperties);
        if ( !(formatProperties.formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) ){
            throw std::runtime_error("Depth attachment specified is not supported");
        }
        VkImageCreateInfo createInfo {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D, 
            .format = m_depthImage.format, 
            .extent = VkExtent3D {
                .width = m_swapchain.extent.width, 
                .height = m_swapchain.extent.height,
                .depth = 1,
            },
            .mipLevels = 1, 
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL, 
            .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        VmaAllocationCreateInfo allocInfo {
            .flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT, 
            .usage = VMA_MEMORY_USAGE_AUTO,
        };
        chk(vmaCreateImage(m_vmaAllocator, &createInfo, &allocInfo, &m_depthImage.handle, &m_depthImage.allocation, nullptr));

        VkImageViewCreateInfo viewCreateInfo {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, 
            .image = m_depthImage.handle,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = m_depthImage.format,
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT, 
                .levelCount = 1,
                .layerCount = 1,
            },
        };
        chk(vkCreateImageView(m_device, &viewCreateInfo, nullptr, &m_depthImage.view));
    }

    void createGraphicsPipeline(void) {
        /*
         * CREATE SHADER MODULE 
         */
        const std::vector<char> shaderBytecode{readFile("shaders/slang.spv")};
        VkShaderModuleCreateInfo shaderCreateInfo {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 
            .codeSize = shaderBytecode.size() * sizeof(char),
            .pCode = reinterpret_cast<const uint32_t*>(shaderBytecode.data()), 
        };
        VkShaderModule shaderModule{};
        vkCreateShaderModule(m_device, &shaderCreateInfo, nullptr, &shaderModule);
        VkPipelineShaderStageCreateInfo vertShaderCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = shaderModule,
            .pName = "vertMain",
        };
        VkPipelineShaderStageCreateInfo fragShaderCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = shaderModule,
            .pName = "fragMain",
        };
        std::array<VkPipelineShaderStageCreateInfo, 2> shaderStages {
            vertShaderCreateInfo,
            fragShaderCreateInfo,
        };

        /**
         * FIXED FUNCTION DESCRIPTION 
         */
        VkVertexInputBindingDescription bindingDesc{Vertex::getBindingDescription()};
        std::array<VkVertexInputAttributeDescription, 2> attribDesc {
            Vertex::getAttributeDescription()
        };
        VkPipelineVertexInputStateCreateInfo vertexInputInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            .vertexBindingDescriptionCount = 1, 
            .pVertexBindingDescriptions = &bindingDesc, 
            .vertexAttributeDescriptionCount = attribDesc.size(), 
            .pVertexAttributeDescriptions = attribDesc.data(),
        };
        VkPipelineInputAssemblyStateCreateInfo inputAssemblyInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            //.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            .topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
        };
        VkViewport viewport {
            .x = 0,
            .y = 0,
            .width  = static_cast<float>(m_swapchain.extent.width), 
            .height = static_cast<float>(m_swapchain.extent.height), 
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        VkRect2D scissor {
            .offset = VkOffset2D{0, 0},
            .extent = m_swapchain.extent,
        };
        VkPipelineViewportStateCreateInfo viewportInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1, 
            .pViewports = &viewport,
            .scissorCount = 1,
            .pScissors = &scissor,
        };
        VkPipelineRasterizationStateCreateInfo rasterInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .depthClampEnable = VK_FALSE,
            .rasterizerDiscardEnable = VK_FALSE,
            .polygonMode = VK_POLYGON_MODE_FILL,
            .cullMode = VK_CULL_MODE_BACK_BIT,
            .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
            .depthBiasEnable = VK_FALSE,
            .lineWidth = 1.0f,
        };
        VkPipelineMultisampleStateCreateInfo multisampleInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
            .sampleShadingEnable = VK_FALSE,
        };
        VkPipelineDepthStencilStateCreateInfo depthStencilInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = VK_TRUE,
            .depthWriteEnable = VK_TRUE,
            .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
        };
        VkPipelineColorBlendAttachmentState blendAttachment {
            .blendEnable = VK_FALSE,
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
        };
        VkPipelineColorBlendStateCreateInfo blendInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .logicOpEnable = VK_FALSE,
            .logicOp = VK_LOGIC_OP_COPY,
            .attachmentCount = 1, 
            .pAttachments = &blendAttachment,
        };
        std::array<VkDynamicState, 2> dynamicStates {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
        };
        VkPipelineDynamicStateCreateInfo dynamicInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, 
            .dynamicStateCount = dynamicStates.size(),
            .pDynamicStates = dynamicStates.data(),
        };

        VkPipelineRenderingCreateInfo renderInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            .colorAttachmentCount = 1, 
            .pColorAttachmentFormats = &m_swapchain.format,
            .depthAttachmentFormat = m_depthImage.format,
        };


        VkPipelineLayoutCreateInfo pipelineLayoutCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 
            .setLayoutCount = 1,
            .pSetLayouts = &m_descriptorSetLayout,
            .pushConstantRangeCount = 0,
        };
        chk(vkCreatePipelineLayout(m_device, &pipelineLayoutCreateInfo, nullptr, &m_graphicsPipelineLayout));

        VkGraphicsPipelineCreateInfo createInfo {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = &renderInfo,
            .stageCount = 2,
            .pStages = shaderStages.data(),
            .pVertexInputState = &vertexInputInfo,
            .pInputAssemblyState = &inputAssemblyInfo,
            .pViewportState = &viewportInfo,
            .pRasterizationState = &rasterInfo, 
            .pMultisampleState = &multisampleInfo,
            .pDepthStencilState = &depthStencilInfo,
            .pColorBlendState = &blendInfo,
            .pDynamicState = &dynamicInfo,
            .layout = m_graphicsPipelineLayout,
            .renderPass = VK_NULL_HANDLE,
        };
        chk(vkCreateGraphicsPipelines(m_device, VK_NULL_HANDLE, 1, &createInfo, nullptr, &m_graphicsPipeline));
        vkDestroyShaderModule(m_device, shaderModule, nullptr);
    }

    void createCommandPool(void) {
        VkCommandPoolCreateInfo createInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = m_queueFamilyIdx,
        };
        chk(vkCreateCommandPool(m_device, &createInfo, nullptr, &m_commandPool));
    }

    /**
     * @TODO Do we need to query the memory properties of the physical device each time 
     */
    uint32_t findMemoryType(const uint32_t typeFilter, const VkMemoryPropertyFlags reqdProperties) {
        VkPhysicalDeviceMemoryProperties memProperties{};
        vkGetPhysicalDeviceMemoryProperties(m_physicalDevice, &memProperties);
        for (uint32_t idx{0}; idx < memProperties.memoryTypeCount; ++idx) {
            bool doesSatisfyType {
                (typeFilter & (1 << idx)) != 0
            };
            bool hasReqdProperty {
               (memProperties.memoryTypes[idx].propertyFlags & reqdProperties) == reqdProperties
            };
            if (doesSatisfyType && hasReqdProperty) {
                return idx;
            }
        }
        throw std::runtime_error("Unable to find suitable memory for buffer");
    }

    AllocatedBuffer createBuffer(VkDeviceSize size, VkBufferUsageFlagBits usage, VkMemoryPropertyFlags properties) {
        AllocatedBuffer buffer{m_device};
        VkBufferCreateInfo bufInfo {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = size,
            .usage = usage, 
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        chk(vkCreateBuffer(m_device, &bufInfo, nullptr, &buffer.handle));

        VkMemoryRequirements memRequirements{}; 
        vkGetBufferMemoryRequirements(m_device, buffer.handle, &memRequirements);
        VkMemoryAllocateInfo allocInfo {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = memRequirements.size,
            .memoryTypeIndex = 
                findMemoryType(memRequirements.memoryTypeBits, properties),
        };
        chk(vkAllocateMemory(m_device, &allocInfo, nullptr, &buffer.memory));

        vkBindBufferMemory(m_device, buffer.handle, buffer.memory, 0);
        return buffer; //@TODO Check if this supports NRVO
    }

    void copyBuffer(AllocatedBuffer &src, AllocatedBuffer &dst, VkDeviceSize size) {
        VkCommandBufferAllocateInfo allocInfo {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = m_commandPool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        VkCommandBuffer copyCommandBuffer{VK_NULL_HANDLE};
        chk(vkAllocateCommandBuffers(m_device, &allocInfo, &copyCommandBuffer));

        VkCommandBufferBeginInfo beginInfo {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        vkBeginCommandBuffer(copyCommandBuffer, &beginInfo);
        VkBufferCopy copyInfo {0, 0, size};
        vkCmdCopyBuffer(copyCommandBuffer, src.handle, dst.handle, 1, &copyInfo);
        vkEndCommandBuffer(copyCommandBuffer);

        VkSubmitInfo submitInfo {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 0, 
            .commandBufferCount = 1,
            .pCommandBuffers = &copyCommandBuffer,
            .signalSemaphoreCount = 0, 
        };
        chk(vkQueueSubmit(m_deviceQueue, 1, &submitInfo, nullptr));
        chk(vkQueueWaitIdle(m_deviceQueue)); 
    }

    void createVertexBuffer(void) {
        m_vertices = readPointCloud("assets/pointcloud");
        VkDeviceSize bufferSize{sizeof(m_vertices) * m_vertices.size()};
        AllocatedBuffer stagingBuffer {
            createBuffer(bufferSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
        };

        m_vertexBuffer = std::move(
                createBuffer(bufferSize, 
                             static_cast<VkBufferUsageFlagBits>(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT), 
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                )
        );

        /** FILL THE VERTICES INTO THE BUFFER */
        void* dataStaging{}; /** @TODO Use std::vector<std::byte> ?? */
        chk(vkMapMemory(m_device, stagingBuffer.memory, 0, bufferSize, 0, &dataStaging));
        std::memcpy(dataStaging, m_vertices.data(), bufferSize);
        vkUnmapMemory(m_device, stagingBuffer.memory);

        copyBuffer(stagingBuffer, m_vertexBuffer, bufferSize);
    }

    void createIndexBuffer(void) {
        VkDeviceSize bufferSize{sizeof(uint16_t) * m_indices.size()};

        AllocatedBuffer stagingBuffer {
            createBuffer(bufferSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
        };

        m_indexBuffer = std::move(
                createBuffer(bufferSize, 
                             static_cast<VkBufferUsageFlagBits>(VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT), 
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                )
        );

        /** FILL THE VERTICES INTO THE BUFFER */
        chk(vkMapMemory(stagingBuffer.associatedDevice, stagingBuffer.memory, 0, bufferSize, 0, &stagingBuffer.mappedData));
        std::memcpy(stagingBuffer.mappedData, m_indices.data(), bufferSize); 
        // Memory is unmapped automatically during AllocatedBuffer destruction 
        
        copyBuffer(stagingBuffer, m_indexBuffer, bufferSize);
    }

    void createUniformBuffer(void) {
        VkDeviceSize bufferSize{sizeof(UniformBufferObject)};
        m_uniformBuffer = std::move(
            createBuffer(bufferSize, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
        );
        vkMapMemory(m_uniformBuffer.associatedDevice, m_uniformBuffer.memory, 0, bufferSize, 0, &m_uniformBuffer.mappedData);
    }

    void createDescriptorPool(void) {
        VkDescriptorPoolSize poolSize {
            .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = 1,
        };
        VkDescriptorPoolCreateInfo poolInfo {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 
            .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT, 
            .maxSets = 1, 
            .poolSizeCount = 1, 
            .pPoolSizes = &poolSize,
        };
        chk(vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_descriptorPool));
    }

    void createDescriptorSets(void) {
        VkDescriptorSetAllocateInfo allocInfo {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 
            .descriptorPool = m_descriptorPool, 
            .descriptorSetCount = 1, 
            .pSetLayouts = &m_descriptorSetLayout,
        };
        chk(vkAllocateDescriptorSets(m_device, &allocInfo, &m_descriptorSet));

        VkDescriptorBufferInfo bufferInfo {
            .buffer = m_uniformBuffer.handle, 
            .offset = 0,
            .range = sizeof(UniformBufferObject),
        };
        VkWriteDescriptorSet descriptorWrite {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = m_descriptorSet, 
            .dstBinding = 0, 
            .dstArrayElement = 0,
            .descriptorCount = 1, 
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .pBufferInfo = &bufferInfo,
        };
        vkUpdateDescriptorSets(m_device, 1, &descriptorWrite, 0, nullptr);
    }

    void createCommandBuffer(void) {
        VkCommandBufferAllocateInfo allocInfo {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 
            .commandPool = m_commandPool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        chk(vkAllocateCommandBuffers(m_device, &allocInfo, &m_commandBuffer));
    }

    /**
     * @TODO Dont do this for one image at a time 
     */
    void transitionImageLayout(VkImage curImage,
                               VkPipelineStageFlags2 srcStageMask, 
                               VkPipelineStageFlags2 dstStageMask,
                               VkAccessFlags2        srcAccessMask, 
                               VkAccessFlags2        dstAccessMask,
                               VkImageLayout         oldLayout, 
                               VkImageLayout         newLayout,
                               VkImageAspectFlags    aspectFlag) {
        VkImageMemoryBarrier2 barrier {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = srcStageMask,
            .srcAccessMask = srcAccessMask,
            .dstStageMask = dstStageMask,
            .dstAccessMask = dstAccessMask, 
            .oldLayout = oldLayout, 
            .newLayout = newLayout,
            .image = curImage,
            .subresourceRange = {
                .aspectMask = aspectFlag, 
                .baseMipLevel = 0,
                .levelCount = 1, 
                .baseArrayLayer = 0, 
                .layerCount = 1,
            },
        };
        VkDependencyInfo depInfo {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .dependencyFlags = {},
            .imageMemoryBarrierCount = 1, 
            .pImageMemoryBarriers = &barrier,
        };
        vkCmdPipelineBarrier2(m_commandBuffer, &depInfo);
    }
                            

    void recordCommandBuffer(uint32_t imageIdx) {
        VkCommandBufferBeginInfo beginInfo {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        chk(vkBeginCommandBuffer(m_commandBuffer, &beginInfo));
        
        transitionImageLayout(
            m_swapchain.images[imageIdx],
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_NONE,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
            VK_IMAGE_ASPECT_COLOR_BIT
        );
        transitionImageLayout(
            m_depthImage.handle, 
            VK_PIPELINE_STAGE_2_NONE,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, 
            VK_ACCESS_2_NONE,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT
        );

        VkClearValue clearColor {
            .color = {0.0f, 0.0f, 0.0f, 1.0f},
        };
        VkRenderingAttachmentInfo attachmentInfo {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = m_swapchain.imageViews[imageIdx],
            .imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL, 
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = clearColor,
        };

        VkClearValue clearDepthStencil {
            .depthStencil = {1.0f, 0},
        };
        VkRenderingAttachmentInfo depthAttachmentInfo {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = m_depthImage.view, 
            .imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .clearValue = clearDepthStencil,
        };

        
        VkRenderingInfo renderInfo {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {
                .offset = {0, 0},
                .extent = m_swapchain.extent,
            },
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &attachmentInfo,
            .pDepthAttachment = &depthAttachmentInfo,
        };

        vkCmdBeginRendering(m_commandBuffer, &renderInfo);
        vkCmdBindPipeline(m_commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_graphicsPipeline);
        VkDeviceSize vBufOffset{0};
        vkCmdBindVertexBuffers(m_commandBuffer, 0, 1, &m_vertexBuffer.handle, &vBufOffset);
        vkCmdBindIndexBuffer(m_commandBuffer, m_indexBuffer.handle, 0, VK_INDEX_TYPE_UINT16);
        vkCmdBindDescriptorSets(m_commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_graphicsPipelineLayout, 0, 1, &m_descriptorSet, 0, nullptr);
        /**
         * @TODO: 
         * @TODO: Dynamic Rendering Viewport and Scissor
         */
        VkViewport viewport{
            .x = 0,
            .y = static_cast<float>(m_swapchain.extent.height),
            .width  = static_cast<float>(m_swapchain.extent.width), 
            .height = -static_cast<float>(m_swapchain.extent.height), 
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        vkCmdSetViewport(m_commandBuffer, 0, 1, &viewport);
        VkRect2D scissor{
            .offset = VkOffset2D{0, 0},
            .extent = m_swapchain.extent,
        };
        vkCmdSetScissor(m_commandBuffer, 0, 1, &scissor);

        vkCmdDraw(m_commandBuffer, static_cast<uint32_t>(m_vertices.size()), 1, 0, 0);
        //vkCmdDrawIndexed(m_commandBuffer, static_cast<uint32_t>(m_indices.size()), 1, 0, 0, 0);
        vkCmdEndRendering(m_commandBuffer);

        transitionImageLayout(
            m_swapchain.images[imageIdx],
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_ACCESS_2_NONE,
            VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            VK_IMAGE_ASPECT_COLOR_BIT
        );
        chk(vkEndCommandBuffer(m_commandBuffer));
    }

    void createSyncPrimitives(void) {
        VkSemaphoreCreateInfo acquireImageInfo {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        };
        chk(vkCreateSemaphore(m_device, &acquireImageInfo, nullptr, &m_acquireSemaphore));

        VkSemaphoreCreateInfo renderFinishedInfo {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        };
        m_renderFinishedSemaphoreList.resize(m_swapchain.images.size());
        for (auto &semaphore : m_renderFinishedSemaphoreList) {
            chk(vkCreateSemaphore(m_device, &renderFinishedInfo, nullptr, &semaphore));
        }

        VkFenceCreateInfo fenceInfo {
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, 
            .flags = VK_FENCE_CREATE_SIGNALED_BIT,
        };
        chk(vkCreateFence(m_device, &fenceInfo, nullptr, &m_drawFence));
    }

    void updateUniformBuffer(uint32_t frameIndex) {
        static auto startTime{std::chrono::high_resolution_clock::now()};
        auto currentTime{std::chrono::high_resolution_clock::now()};
        float time{std::chrono::duration<float, std::chrono::seconds::period>(currentTime - startTime).count()};
        UniformBufferObject ubo{};
        /*ubo.model = glm::rotate(glm::mat4{1.0f}, time * glm::radians(90.0f), glm::vec3(0.0f, 0.0f, 1.0f));
        ubo.view = glm::lookAt(glm::vec3{2.0f, 2.0f, 2.0f}, glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f, 0.0f, 1.0f});
        ubo.proj = glm::perspective(glm::radians(45.0f), static_cast<float>(m_swapchain.extent.width) / static_cast<float>(m_swapchain.extent.height), 0.1f, 10.0f);*/
        
        ubo.model = glm::mat4(1.0f);

        // View
        ubo.view = glm::lookAt(
            glm::vec3(8.0f, -3.0f, 4.0f),
            glm::vec3(0.0f,  0.0f,  0.0f),
            glm::vec3(0.0f, -1.0f,  0.0f)
        );
        ubo.view = glm::rotate(ubo.view, glm::radians(10.0f * time), glm::vec3(0.0, 1.0, 0.0f));

        // Projection
        float w = 1280.0f, h = 768.0f;
        float fx = 500.0f, fy = 500.0f;
        float cx = w / 2.0f, cy = h / 2.0f;
        float n = 0.1f, f = 1000.0f;


        float fovY = 2.0f * std::atan(h / (2.0f * fy));
        float aspect = w / h;

        ubo.proj = glm::perspective(fovY, aspect, n, f);

        std::memcpy(m_uniformBuffer.mappedData, &ubo, sizeof(ubo));
    }

    void drawFrame(void) {
        chk(vkWaitForFences(m_device, 1, &m_drawFence, VK_TRUE, UINT64_MAX));
        vkResetFences(m_device, 1, &m_drawFence);
        
        uint32_t curImgIdx{~0u};
        chk(vkAcquireNextImageKHR(m_device, m_swapchain.handle, UINT64_MAX, m_acquireSemaphore, VK_NULL_HANDLE, &curImgIdx));

        updateUniformBuffer(curImgIdx);

        recordCommandBuffer(curImgIdx);

        VkPipelineStageFlags waitDstStageMask {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT};
        VkSubmitInfo submitInfo {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, 
            .waitSemaphoreCount = 1, 
            .pWaitSemaphores = &m_acquireSemaphore, 
            .pWaitDstStageMask = &waitDstStageMask, 
            .commandBufferCount = 1, 
            .pCommandBuffers = &m_commandBuffer, 
            .signalSemaphoreCount = 1, 
            .pSignalSemaphores = &m_renderFinishedSemaphoreList[curImgIdx],
        };
        chk(vkQueueSubmit(m_deviceQueue, 1, &submitInfo, m_drawFence));

        VkPresentInfoKHR presentInfo {
            .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, 
            .waitSemaphoreCount = 1, 
            .pWaitSemaphores = &m_renderFinishedSemaphoreList[curImgIdx], 
            .swapchainCount = 1, 
            .pSwapchains = &m_swapchain.handle, 
            .pImageIndices = &curImgIdx,
        };
        chk(vkQueuePresentKHR(m_deviceQueue, &presentInfo));
    }

    std::vector<Vertex> readPointCloud(const std::string& filename) {
        std::ifstream file{filename};
        if (!file.is_open()) {
            throw std::runtime_error("Failed to open file: " + filename);
        }

        std::vector<Vertex> vertices{};
        std::string line{};

        while (std::getline(file, line)) {
            std::stringstream ss{line};
            Vertex v{};
            char comma{};

            if (ss >> v.pos.x >> comma
                   >> v.pos.y >> comma
                   >> v.pos.z >> comma
                   >> v.color.r >> comma
                   >> v.color.g >> comma
                   >> v.color.b) {
                vertices.push_back(v);
            }
        }
        return vertices;
    }

    void initVulkan(void) {
        createInstance();
        createSurface();
        selectPhysicalDevice();
        createLogicalDevice();
        setupVma();
        createSwapchain();
        createDescriptorSetLayout();
        createDepthImage();
        createGraphicsPipeline();
        createCommandPool();
        createCommandBuffer();
        createVertexBuffer();
        createIndexBuffer();
        createUniformBuffer();
        createDescriptorPool();
        createDescriptorSets();
        createSyncPrimitives();
    }

    void init(void) {
        initWindow();
        initVulkan();
    }

    void cleanup(void) {
        vkDeviceWaitIdle(m_device);
        /** Sync Objects */
        vkDestroySemaphore(m_device, m_acquireSemaphore, nullptr);
        for (auto &semaphore : m_renderFinishedSemaphoreList) {
            vkDestroySemaphore(m_device, semaphore, nullptr);
        }
        vkDestroyFence(m_device, m_drawFence, nullptr);

        /** Buffers and Images */
        m_vertexBuffer.reset();
        m_indexBuffer.reset();
        m_uniformBuffer.reset();

        m_depthImage.reset(m_device, m_vmaAllocator);

        vmaDestroyAllocator(m_vmaAllocator);

        vkDestroyDescriptorPool(m_device, m_descriptorPool, nullptr);

        vkDestroyCommandPool(m_device, m_commandPool, nullptr);
        vkDestroyPipeline(m_device, m_graphicsPipeline, nullptr);
        vkDestroyPipelineLayout(m_device, m_graphicsPipelineLayout, nullptr);
        vkDestroyDescriptorSetLayout(m_device, m_descriptorSetLayout, nullptr);
        for (auto &imageView : m_swapchain.imageViews) {
            vkDestroyImageView(m_device, imageView, nullptr);
        }
        vkDestroySwapchainKHR(m_device, m_swapchain.handle, nullptr);
        vkDestroyDevice(m_device, nullptr);
        vkDestroySurfaceKHR(m_instance, m_surface, nullptr);
        vkDestroyInstance(m_instance, nullptr);
        glfwDestroyWindow(m_win);
        glfwTerminate();
    }
};

int main() {
    
    VulkanApp app{};

    while (!glfwWindowShouldClose(app.m_win)) {
        glfwPollEvents();
        app.drawFrame();
    }

    return 0;
}
