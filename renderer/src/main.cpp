#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <iostream>
#include <string>

#include "renderer.h"
#include "mesh.h"
#include "camera.h"
#include "animation.h"

static Camera g_camera(2.0f, 30.0f, 20.0f);
static bool g_mouse_pressed = false;
static bool g_middle_pressed = false;
static double g_last_x = 0, g_last_y = 0;
static bool g_animate = true;
static bool g_wireframe = false;

void mouse_button_callback(GLFWwindow* window, int button, int action, int mods) {
    if (button == GLFW_MOUSE_BUTTON_LEFT) {
        g_mouse_pressed = (action == GLFW_PRESS);
        glfwGetCursorPos(window, &g_last_x, &g_last_y);
    }
    if (button == GLFW_MOUSE_BUTTON_MIDDLE) {
        g_middle_pressed = (action == GLFW_PRESS);
        glfwGetCursorPos(window, &g_last_x, &g_last_y);
    }
}

void cursor_pos_callback(GLFWwindow* window, double xpos, double ypos) {
    float dx = (float)(xpos - g_last_x);
    float dy = (float)(ypos - g_last_y);
    g_last_x = xpos;
    g_last_y = ypos;

    if (g_mouse_pressed) {
        g_camera.orbit(dx, -dy);
    }
    if (g_middle_pressed) {
        g_camera.pan(-dx, dy);
    }
}

void scroll_callback(GLFWwindow* window, double xoffset, double yoffset) {
    g_camera.zoom((float)yoffset);
}

void key_callback(GLFWwindow* window, int key, int scancode, int action, int mods) {
    if (action != GLFW_PRESS) return;
    if (key == GLFW_KEY_ESCAPE) glfwSetWindowShouldClose(window, true);
    if (key == GLFW_KEY_R) g_camera.reset();
    if (key == GLFW_KEY_SPACE) g_animate = !g_animate;
    if (key == GLFW_KEY_W) g_wireframe = !g_wireframe;
}

int main(int argc, char** argv) {
    std::string mesh_path = "outputs/export/ground_truth.obj";
    if (argc > 1) {
        mesh_path = argv[1];
    }

    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW" << std::endl;
        return -1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#endif

    GLFWwindow* window = glfwCreateWindow(1280, 720, "NeuroMesh Viewer", nullptr, nullptr);
    if (!window) {
        std::cerr << "Failed to create GLFW window" << std::endl;
        glfwTerminate();
        return -1;
    }

    glfwMakeContextCurrent(window);
    glfwSetMouseButtonCallback(window, mouse_button_callback);
    glfwSetCursorPosCallback(window, cursor_pos_callback);
    glfwSetScrollCallback(window, scroll_callback);
    glfwSetKeyCallback(window, key_callback);
    glfwSwapInterval(1);

    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        std::cerr << "Failed to initialize GLAD" << std::endl;
        return -1;
    }

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);

    ShaderProgram shader;
    if (!shader.load("shaders/phong.vert", "shaders/phong.frag")) {
        std::cerr << "Failed to load shaders" << std::endl;
        return -1;
    }

    Mesh mesh;
    if (!mesh.load_obj(mesh_path)) {
        std::cerr << "Failed to load mesh: " << mesh_path << std::endl;
        std::cerr << "Run the Python pipeline first to generate meshes." << std::endl;
        return -1;
    }
    mesh.upload_to_gpu();

    Skeleton skeleton;
    skeleton.build_default((int)mesh.vertex_count());

    float anim_time = 0.0f;
    int frame_count = 0;
    double fps_time = glfwGetTime();

    std::cout << "Controls:" << std::endl;
    std::cout << "  Left mouse: orbit camera" << std::endl;
    std::cout << "  Middle mouse: pan" << std::endl;
    std::cout << "  Scroll: zoom" << std::endl;
    std::cout << "  Space: toggle animation" << std::endl;
    std::cout << "  W: toggle wireframe" << std::endl;
    std::cout << "  R: reset camera" << std::endl;
    std::cout << "  Esc: quit" << std::endl;

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        if (g_animate) {
            anim_time += 0.016f;
            auto pose = skeleton.compute_pose(anim_time);
            mesh.apply_skeleton_pose(pose, skeleton.vertex_weights);
        }

        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        if (width == 0 || height == 0) continue;

        glViewport(0, 0, width, height);
        glClearColor(0.15f, 0.15f, 0.2f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        if (g_wireframe) {
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
        } else {
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
        }

        shader.use();
        float aspect = (float)width / (float)height;
        shader.set_mat4("model", glm::mat4(1.0f));
        shader.set_mat4("view", g_camera.get_view_matrix());
        shader.set_mat4("projection", g_camera.get_projection_matrix(aspect));
        shader.set_vec3("lightPos", glm::vec3(2.0f, 3.0f, 2.0f));
        shader.set_vec3("viewPos", g_camera.get_position());
        shader.set_vec3("lightColor", glm::vec3(1.0f, 0.98f, 0.95f));
        shader.set_float("ambientStrength", 0.25f);
        shader.set_float("specularStrength", 0.4f);
        shader.set_float("shininess", 32.0f);

        mesh.draw();

        glfwSwapBuffers(window);

        frame_count++;
        double current_time = glfwGetTime();
        if (current_time - fps_time >= 2.0) {
            double fps = frame_count / (current_time - fps_time);
            std::string title = "NeuroMesh Viewer | " + std::to_string((int)fps) + " FPS";
            glfwSetWindowTitle(window, title.c_str());
            frame_count = 0;
            fps_time = current_time;
        }
    }

    mesh.cleanup();
    shader.cleanup();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
