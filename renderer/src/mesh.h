#pragma once
#include <string>
#include <vector>
#include <glm/glm.hpp>

struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec3 color;
};

struct Joint {
    int parent;
    glm::vec3 rest_position;
    glm::mat4 local_transform;
    glm::mat4 global_transform;
};

class Mesh {
public:
    Mesh() = default;
    bool load_obj(const std::string& filepath);
    void compute_normals();
    void apply_skeleton_pose(const std::vector<glm::mat4>& joint_transforms,
                             const std::vector<std::vector<std::pair<int,float>>>& weights);
    void upload_to_gpu();
    void draw();
    void cleanup();

    const std::vector<Vertex>& get_vertices() const { return vertices_; }
    unsigned int get_vao() const { return vao_; }
    size_t vertex_count() const { return vertices_.size(); }

private:
    std::vector<Vertex> vertices_;
    std::vector<Vertex> rest_vertices_;
    std::vector<unsigned int> indices_;
    unsigned int vao_ = 0, vbo_ = 0, ebo_ = 0;
    bool gpu_initialized_ = false;
};
