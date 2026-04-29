#pragma once
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

class Camera {
public:
    Camera(float distance = 2.0f, float yaw = 0.0f, float pitch = 15.0f);

    glm::mat4 get_view_matrix() const;
    glm::mat4 get_projection_matrix(float aspect_ratio) const;
    glm::vec3 get_position() const;

    void orbit(float dx, float dy);
    void zoom(float delta);
    void pan(float dx, float dy);
    void reset();

private:
    float distance_;
    float yaw_;
    float pitch_;
    glm::vec3 target_;
    float fov_;
    float near_plane_;
    float far_plane_;
};
