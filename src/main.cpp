#include "basic_vulkan.h"

int main() {
    
    VulkanApp app{};
    app.createVertexBuffer();

    while (!glfwWindowShouldClose(app.m_win)) {
        glfwPollEvents();
        app.drawFrame();
    }

    return 0;
}
