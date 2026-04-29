#pragma once
#include <vector>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include "mesh.h"

struct Skeleton {
    std::vector<Joint> joints;
    std::vector<std::vector<std::pair<int,float>>> vertex_weights;

    void build_default(int num_vertices);
    std::vector<glm::mat4> compute_pose(float time) const;
};
