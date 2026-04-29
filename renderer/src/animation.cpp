#include "animation.h"
#include <cmath>
#include <algorithm>

void Skeleton::build_default(int num_vertices) {
    joints.clear();
    joints.resize(5);

    joints[0] = {-1, glm::vec3(0, 0, 0), glm::mat4(1.0f), glm::mat4(1.0f)};
    joints[1] = {0,  glm::vec3(0, 0.3f, 0), glm::mat4(1.0f), glm::mat4(1.0f)};
    joints[2] = {1,  glm::vec3(0, 0.55f, 0), glm::mat4(1.0f), glm::mat4(1.0f)};
    joints[3] = {0,  glm::vec3(-0.1f, -0.3f, 0), glm::mat4(1.0f), glm::mat4(1.0f)};
    joints[4] = {0,  glm::vec3(0.1f, -0.3f, 0), glm::mat4(1.0f), glm::mat4(1.0f)};

    vertex_weights.resize(num_vertices);
    for (int i = 0; i < num_vertices; i++) {
        vertex_weights[i].push_back({0, 0.5f});
        vertex_weights[i].push_back({1, 0.5f});
    }
}

std::vector<glm::mat4> Skeleton::compute_pose(float time) const {
    std::vector<glm::mat4> transforms(joints.size(), glm::mat4(1.0f));

    float swing = std::sin(time * 2.0f) * 0.15f;

    for (size_t i = 0; i < joints.size(); i++) {
        glm::mat4 local = glm::translate(glm::mat4(1.0f), joints[i].rest_position);

        if (i == 1) {
            local = glm::rotate(local, swing * 0.3f, glm::vec3(0, 0, 1));
        } else if (i == 3) {
            local = glm::rotate(local, swing, glm::vec3(1, 0, 0));
        } else if (i == 4) {
            local = glm::rotate(local, -swing, glm::vec3(1, 0, 0));
        }

        int parent = joints[i].parent;
        if (parent >= 0) {
            transforms[i] = transforms[parent] * local;
        } else {
            transforms[i] = local;
        }
    }

    return transforms;
}
