#include "mesh.h"
#include <glad/glad.h>
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <glm/gtc/matrix_transform.hpp>

bool Mesh::load_obj(const std::string& filepath) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        std::cerr << "Failed to open: " << filepath << std::endl;
        return false;
    }

    std::vector<glm::vec3> positions;
    std::vector<glm::vec3> normals;
    std::vector<std::vector<unsigned int>> face_indices;

    std::string line;
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        std::string prefix;
        iss >> prefix;

        if (prefix == "v") {
            glm::vec3 pos;
            iss >> pos.x >> pos.y >> pos.z;
            positions.push_back(pos);
        } else if (prefix == "vn") {
            glm::vec3 n;
            iss >> n.x >> n.y >> n.z;
            normals.push_back(n);
        } else if (prefix == "f") {
            std::vector<unsigned int> face;
            std::string token;
            while (iss >> token) {
                unsigned int idx = 0;
                size_t slash = token.find('/');
                if (slash != std::string::npos) {
                    idx = std::stoi(token.substr(0, slash)) - 1;
                } else {
                    idx = std::stoi(token) - 1;
                }
                face.push_back(idx);
            }
            face_indices.push_back(face);
        }
    }

    vertices_.clear();
    indices_.clear();

    for (size_t i = 0; i < positions.size(); i++) {
        Vertex v;
        v.position = positions[i];
        v.normal = glm::vec3(0.0f);

        float height_normalized = (positions[i].y + 0.6f) / 1.3f;
        height_normalized = std::clamp(height_normalized, 0.0f, 1.0f);
        v.color = glm::mix(
            glm::vec3(0.3f, 0.5f, 0.8f),
            glm::vec3(0.9f, 0.7f, 0.4f),
            height_normalized
        );
        vertices_.push_back(v);
    }

    for (auto& face : face_indices) {
        if (face.size() >= 3) {
            for (size_t i = 1; i < face.size() - 1; i++) {
                indices_.push_back(face[0]);
                indices_.push_back(face[i]);
                indices_.push_back(face[i + 1]);
            }
        }
    }

    compute_normals();
    rest_vertices_ = vertices_;

    std::cout << "Loaded mesh: " << positions.size() << " vertices, "
              << face_indices.size() << " faces" << std::endl;
    return true;
}

void Mesh::compute_normals() {
    for (auto& v : vertices_) {
        v.normal = glm::vec3(0.0f);
    }

    for (size_t i = 0; i + 2 < indices_.size(); i += 3) {
        unsigned int i0 = indices_[i];
        unsigned int i1 = indices_[i + 1];
        unsigned int i2 = indices_[i + 2];

        if (i0 >= vertices_.size() || i1 >= vertices_.size() || i2 >= vertices_.size())
            continue;

        glm::vec3 edge1 = vertices_[i1].position - vertices_[i0].position;
        glm::vec3 edge2 = vertices_[i2].position - vertices_[i0].position;
        glm::vec3 face_normal = glm::cross(edge1, edge2);

        vertices_[i0].normal += face_normal;
        vertices_[i1].normal += face_normal;
        vertices_[i2].normal += face_normal;
    }

    for (auto& v : vertices_) {
        float len = glm::length(v.normal);
        if (len > 1e-6f) {
            v.normal = glm::normalize(v.normal);
        } else {
            v.normal = glm::vec3(0.0f, 1.0f, 0.0f);
        }
    }
}

void Mesh::apply_skeleton_pose(
    const std::vector<glm::mat4>& joint_transforms,
    const std::vector<std::vector<std::pair<int,float>>>& weights
) {
    for (size_t i = 0; i < vertices_.size() && i < weights.size(); i++) {
        glm::vec4 pos(0.0f);
        for (auto& [joint_idx, weight] : weights[i]) {
            if (joint_idx >= 0 && joint_idx < (int)joint_transforms.size()) {
                pos += weight * (joint_transforms[joint_idx] *
                       glm::vec4(rest_vertices_[i].position, 1.0f));
            }
        }
        vertices_[i].position = glm::vec3(pos);
    }
    compute_normals();

    if (gpu_initialized_) {
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        glBufferSubData(GL_ARRAY_BUFFER, 0,
                       vertices_.size() * sizeof(Vertex), vertices_.data());
    }
}

void Mesh::upload_to_gpu() {
    if (gpu_initialized_) {
        cleanup();
    }

    glGenVertexArrays(1, &vao_);
    glGenBuffers(1, &vbo_);
    glGenBuffers(1, &ebo_);

    glBindVertexArray(vao_);

    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBufferData(GL_ARRAY_BUFFER, vertices_.size() * sizeof(Vertex),
                 vertices_.data(), GL_DYNAMIC_DRAW);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo_);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices_.size() * sizeof(unsigned int),
                 indices_.data(), GL_STATIC_DRAW);

    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                         (void*)offsetof(Vertex, position));
    glEnableVertexAttribArray(0);

    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                         (void*)offsetof(Vertex, normal));
    glEnableVertexAttribArray(1);

    glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                         (void*)offsetof(Vertex, color));
    glEnableVertexAttribArray(2);

    glBindVertexArray(0);
    gpu_initialized_ = true;
}

void Mesh::draw() {
    if (!gpu_initialized_) return;
    glBindVertexArray(vao_);
    glDrawElements(GL_TRIANGLES, (GLsizei)indices_.size(), GL_UNSIGNED_INT, 0);
    glBindVertexArray(0);
}

void Mesh::cleanup() {
    if (gpu_initialized_) {
        glDeleteVertexArrays(1, &vao_);
        glDeleteBuffers(1, &vbo_);
        glDeleteBuffers(1, &ebo_);
        gpu_initialized_ = false;
    }
}
